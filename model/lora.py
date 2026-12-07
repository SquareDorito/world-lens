"""Custom lightweight LoRALinear with runtime alpha scaling, batched dual-alpha execution, and fast QR-SVD."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2")


class LoRALinear(nn.Module):
    """Drop-in Linear layer supporting runtime alpha-scaled LoRA deltas:

        W_eff(alpha) = W_0 + alpha * (lora_scale / r) * (B @ A)

    Supports scalar float alpha OR per-batch alpha tensor of shape (B,) so a single
    B=2 forward pass evaluates Base (alpha=0) and Post-Trained (alpha=user) together.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.base = nn.Linear(in_features, out_features, bias=bias)

        self.r: int = 0
        self.lora_scale: float = 0.0
        self.lora_A: Optional[nn.Parameter] = None
        self.lora_B: Optional[nn.Parameter] = None

    @property
    def has_adapter(self) -> bool:
        return self.r > 0 and self.lora_A is not None and self.lora_B is not None

    @property
    def scaling(self) -> float:
        return (self.lora_scale / self.r) if self.r > 0 else 0.0

    def attach_adapter(self, r: int = 8, lora_scale: float = 16.0) -> None:
        device = self.base.weight.device
        dtype = self.base.weight.dtype
        self.r = int(r)
        self.lora_scale = float(lora_scale)

        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def detach_adapter(self) -> None:
        self.r = 0
        self.lora_scale = 0.0
        self.lora_A = None
        self.lora_B = None

    def delta_weight(self, alpha: float = 1.0) -> torch.Tensor:
        """Materialize dense Delta W = alpha * (lora_scale / r) * (B @ A)."""
        if not self.has_adapter:
            return torch.zeros_like(self.base.weight)
        assert self.lora_A is not None and self.lora_B is not None
        return (alpha * self.scaling) * (self.lora_B @ self.lora_A)

    @torch.no_grad()
    def fast_svd(self, alpha: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact low-rank SVD of Delta W in O(d * r^2) via QR factorization.

        Returns (U, S, Vh) where U is (out, r), S is (r,), Vh is (r, in).
        """
        if not self.has_adapter:
            raise RuntimeError("No LoRA adapter attached to this module.")
        assert self.lora_A is not None and self.lora_B is not None

        b_mat = self.lora_B.detach().float().cpu() * (alpha * self.scaling)  # (out, r)
        a_mat = self.lora_A.detach().float().cpu()  # (r, in)

        q_b, r_b = torch.linalg.qr(b_mat, mode="reduced")  # (out, r), (r, r)
        q_a, r_a = torch.linalg.qr(a_mat.t(), mode="reduced")  # (in, r), (r, r)
        core = r_b @ r_a.t()  # (r, r)
        u_c, s, vh_c = torch.linalg.svd(core, full_matrices=False)
        u = q_b @ u_c  # (out, r)
        vh = vh_c @ q_a.t()  # (r, in)
        return u, s, vh

    def forward(self, x: torch.Tensor, alpha: float | torch.Tensor = 0.0) -> torch.Tensor:
        out = self.base(x)
        if not self.has_adapter:
            return out

        if isinstance(alpha, (int, float)):
            if alpha == 0.0:
                return out
            assert self.lora_A is not None and self.lora_B is not None
            delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * (self.scaling * float(alpha))
            return out + delta

        # Batched per-sample alpha tensor: shape (B,) broadcast over (B, ..., out_features)
        assert self.lora_A is not None and self.lora_B is not None
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        view_shape = [alpha.shape[0]] + [1] * (x.ndim - 1)
        alpha_t = alpha.to(device=x.device, dtype=x.dtype).view(*view_shape)
        return out + alpha_t * delta


def iter_lora_modules(model: nn.Module) -> Iterator[Tuple[str, LoRALinear]]:
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            yield name, module


def attach_lora(
    model: nn.Module,
    r: int = 8,
    lora_scale: float = 16.0,
    freeze_base: bool = True,
) -> int:
    """Attach LoRA adapters to all LoRALinear modules; returns count of trainable LoRA params."""
    if freeze_base:
        for p in model.parameters():
            p.requires_grad_(False)

    trainable = 0
    for _, mod in iter_lora_modules(model):
        mod.attach_adapter(r=r, lora_scale=lora_scale)
        assert mod.lora_A is not None and mod.lora_B is not None
        mod.lora_A.requires_grad_(True)
        mod.lora_B.requires_grad_(True)
        trainable += mod.lora_A.numel() + mod.lora_B.numel()
    return trainable


def save_lora_adapter(
    model: nn.Module,
    path: str | Path,
    metadata: Dict[str, object],
) -> None:
    """Save standalone LoRA adapter weights and metadata JSON dictionary."""
    adapters: Dict[str, Dict[str, object]] = {}
    for name, mod in iter_lora_modules(model):
        if mod.has_adapter:
            assert mod.lora_A is not None and mod.lora_B is not None
            adapters[name] = {
                "r": mod.r,
                "lora_scale": mod.lora_scale,
                "lora_A": mod.lora_A.detach().cpu(),
                "lora_B": mod.lora_B.detach().cpu(),
            }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"metadata": metadata, "adapters": adapters}, out_path)


def load_lora_adapter(
    model: nn.Module,
    path: str | Path,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Load standalone LoRA adapter weights into an existing model."""
    dev = device or next(model.parameters()).device
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    adapters = ckpt["adapters"]

    mod_map = dict(iter_lora_modules(model))
    for name, spec in adapters.items():
        if name not in mod_map:
            raise KeyError(f"Adapter target module '{name}' not found in model")
        mod = mod_map[name]
        mod.attach_adapter(r=int(spec["r"]), lora_scale=float(spec["lora_scale"]))
        assert mod.lora_A is not None and mod.lora_B is not None
        with torch.no_grad():
            mod.lora_A.copy_(spec["lora_A"].to(dev))
            mod.lora_B.copy_(spec["lora_B"].to(dev))

    return ckpt.get("metadata", {})

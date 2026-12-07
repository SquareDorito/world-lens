"""Compact strictly-patchwise 8x8 EMA VQ-VAE visual tokenizer with dead-code reset.

Maps 64x64 RGB frames <-> 8x8 discrete spatial codebook indices (K=256) via
non-overlapping 8x8 patch projections so token (r, c) aligns 1:1 with pixels
[8r:8(r+1), 8c:8(c+1)] with zero receptive-field bleed across patch boundaries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VQVAEConfig:
    in_channels: int = 3
    hidden_dim: int = 192
    embedding_dim: int = 32
    num_embeddings: int = 256
    commitment_cost: float = 0.25
    ema_decay: float = 0.95
    dead_code_threshold: float = 0.05

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class PatchResBlock(nn.Module):
    """Per-patch 1x1 residual MLP block (strictly local to each 8x8 patch)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class VectorQuantizerEMA(nn.Module):
    """Vector Quantizer with Exponential Moving Average updates and dead-code restarts."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        commitment_cost: float = 0.25,
        decay: float = 0.95,
        dead_code_threshold: float = 0.05,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.dead_code_threshold = dead_code_threshold
        self.eps = eps

        embed = torch.randn(num_embeddings, embedding_dim) * 0.1
        self.register_buffer("embedding", embed)
        self.register_buffer("cluster_size", torch.ones(num_embeddings))
        self.register_buffer("embed_avg", embed.clone())
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.int64))

    def _init_from_batch(self, flat_x: torch.Tensor) -> None:
        n = flat_x.shape[0]
        if n >= self.num_embeddings:
            idx = torch.randperm(n, device=flat_x.device)[: self.num_embeddings]
        else:
            idx = torch.randint(0, n, (self.num_embeddings,), device=flat_x.device)
        chosen = flat_x[idx].detach()
        self.embedding.copy_(chosen)
        self.embed_avg.copy_(chosen)
        self.cluster_size.fill_(1.0)
        self.initialized.fill_(1)

    def forward(self, z_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        # z_e: (B, D, 8, 8)
        b, d, h, w = z_e.shape
        z_perm = z_e.permute(0, 2, 3, 1).contiguous()  # (B, 8, 8, D)
        flat_x = z_perm.view(-1, d)  # (N, D)

        if self.training and int(self.initialized.item()) == 0:
            self._init_from_batch(flat_x)

        distances = (
            flat_x.pow(2).sum(dim=1, keepdim=True)
            + self.embedding.pow(2).sum(dim=1)
            - 2.0 * flat_x @ self.embedding.t()
        )
        indices = torch.argmin(distances, dim=1)
        quantized = F.embedding(indices, self.embedding).view(b, h, w, d)

        if self.training:
            with torch.no_grad():
                encodings = F.one_hot(indices, self.num_embeddings).to(flat_x.dtype)
                batch_counts = encodings.sum(dim=0)
                batch_sum = encodings.t() @ flat_x

                self.cluster_size.mul_(self.decay).add_(batch_counts, alpha=1.0 - self.decay)
                self.embed_avg.mul_(self.decay).add_(batch_sum, alpha=1.0 - self.decay)

                n_total = self.cluster_size.sum()
                smoothed = (
                    (self.cluster_size + self.eps)
                    / (n_total + self.num_embeddings * self.eps)
                    * n_total
                )
                self.embedding.copy_(self.embed_avg / smoothed.unsqueeze(1))

                # Revive genuinely unused codes
                dead_mask = self.cluster_size < self.dead_code_threshold
                n_dead = int(dead_mask.sum().item())
                if n_dead > 0 and flat_x.shape[0] > 0:
                    rand_idx = torch.randint(0, flat_x.shape[0], (n_dead,), device=flat_x.device)
                    replacements = flat_x[rand_idx].detach() + 1e-3 * torch.randn(
                        (n_dead, d), device=flat_x.device
                    )
                    self.embedding[dead_mask] = replacements
                    self.embed_avg[dead_mask] = replacements
                    self.cluster_size[dead_mask] = 1.0

        commitment_loss = self.commitment_cost * F.mse_loss(z_perm, quantized.detach())
        quantized_st = z_perm + (quantized - z_perm).detach()
        quantized_st = quantized_st.permute(0, 3, 1, 2).contiguous()

        unique_ratio = float(torch.unique(indices).numel()) / float(self.num_embeddings)
        return quantized_st, indices.view(b, h, w), commitment_loss, unique_ratio

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        emb = F.embedding(indices.long(), self.embedding)
        return emb.permute(0, 3, 1, 2).contiguous()


class VQVAE(nn.Module):
    """Strictly patchwise 64x64 -> 8x8 VQ-VAE (exact 1:1 patch-to-pixel mapping)."""

    def __init__(self, cfg: VQVAEConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or VQVAEConfig()
        c = self.cfg.hidden_dim
        d = self.cfg.embedding_dim

        self.encoder = nn.Sequential(
            nn.Conv2d(self.cfg.in_channels, c, kernel_size=8, stride=8),
            PatchResBlock(c),
            PatchResBlock(c),
            nn.SiLU(),
            nn.Conv2d(c, d, kernel_size=1),
        )

        self.quantizer = VectorQuantizerEMA(
            num_embeddings=self.cfg.num_embeddings,
            embedding_dim=d,
            commitment_cost=self.cfg.commitment_cost,
            decay=self.cfg.ema_decay,
            dead_code_threshold=self.cfg.dead_code_threshold,
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(d, c, kernel_size=1),
            PatchResBlock(c),
            PatchResBlock(c),
            nn.SiLU(),
            nn.ConvTranspose2d(c, self.cfg.in_channels, kernel_size=8, stride=8),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        z_e = self.encoder(x)
        z_q, indices, commit_loss, batch_usage = self.quantizer(z_e)
        recon = self.decoder(z_q)
        return recon, indices, commit_loss, batch_usage

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode float32 (B, 3, 64, 64) in [0, 1] -> int64 token grid (B, 8, 8)."""
        z_e = self.encoder(x)
        _, indices, _, _ = self.quantizer(z_e)
        return indices

    @torch.no_grad()
    def decode_tokens(self, indices: torch.Tensor) -> torch.Tensor:
        """Decode int64 token grid (B, 8, 8) -> float32 (B, 3, 64, 64) in [0, 1]."""
        z_q = self.quantizer.decode_indices(indices)
        return self.decoder(z_q)


def frames_to_tensor(frames_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert uint8 (..., 64, 64, 3) to float32 (..., 3, 64, 64) in [0, 1]."""
    arr = np.asarray(frames_uint8, dtype=np.float32) / 255.0
    if arr.ndim == 3:
        arr = arr[None, ...]
    t = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    return t.to(device)


def tensor_to_frames(x: torch.Tensor) -> np.ndarray:
    """Convert float32 (B, 3, 64, 64) in [0, 1] to uint8 (B, 64, 64, 3)."""
    arr = x.detach().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
    return arr.permute(0, 2, 3, 1).cpu().numpy()


def compute_psnr(recon: torch.Tensor, target: torch.Tensor) -> float:
    mse = float(F.mse_loss(recon, target).item())
    if mse <= 1e-10:
        return 100.0
    return float(-10.0 * np.log10(mse))


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_vqvae(checkpoint_path: str, device: torch.device | None = None) -> VQVAE:
    dev = device or get_device()
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    cfg = VQVAEConfig(**ckpt["config"])
    model = VQVAE(cfg).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model

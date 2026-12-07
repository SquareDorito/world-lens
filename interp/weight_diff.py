"""Offline weight-diffing and SVD spectrum analyzer for LoRA post-training.

Computes per-layer and per-module:
  - Frobenius norm ||Delta W||_F and relative shift ||Delta W||_F / ||W_0||_F
  - Exact low-rank singular values via QR-SVD and spectral effective rank
  - Subspace alignment between top Delta W singular vectors and W_0's top-16 subspace
  - Per-head weight-shift breakdown across Q/K/V/O projections
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from env.vqvae import get_device
from interp.narrator import DeterministicNarrator
from model.lora import LoRALinear, load_lora_adapter
from model.transformer import WorldModelTransformer, load_world_model


def _effective_rank(singular_values: np.ndarray) -> float:
    energy = singular_values.astype(np.float64) ** 2
    total = float(energy.sum())
    if total <= 1e-12:
        return 0.0
    p = energy / total
    p = p[p > 1e-12]
    entropy = -float(np.sum(p * np.log(p)))
    return float(np.exp(entropy))


@torch.no_grad()
def _subspace_alignment(base_weight: torch.Tensor, u_delta: torch.Tensor, top_k_base: int = 16, top_k_delta: int = 2) -> float:
    """Measure fraction of Delta W's top-k left singular subspace lying in W_0's top-16 subspace.

    Returns a value in [0, 1]:
      - Near 1.0: LoRA primarily amplifies/reweights existing base directions.
      - Near 0.0: LoRA injects orthogonal ("intruder") directions into the layer.
    """
    w0 = base_weight.detach().float().cpu()
    u0, _, _ = torch.linalg.svd(w0, full_matrices=False)
    k0 = min(top_k_base, u0.shape[1])
    kd = min(top_k_delta, u_delta.shape[1])
    if k0 == 0 or kd == 0:
        return 0.0
    proj = u0[:, :k0].t() @ u_delta[:, :kd].float().cpu()  # (k0, kd)
    return float(torch.clamp((proj.pow(2).sum() / float(kd)), 0.0, 1.0).item())


@torch.no_grad()
def _per_head_relative_norms(
    mod: LoRALinear,
    module_short: str,
    n_heads: int,
    head_dim: int,
    alpha: float = 1.0,
) -> List[float]:
    dw = mod.delta_weight(alpha=alpha).detach().float().cpu()
    w0 = mod.base.weight.detach().float().cpu()
    norms: List[float] = []
    for h in range(n_heads):
        sl = slice(h * head_dim, (h + 1) * head_dim)
        if module_short in ("q_proj", "k_proj", "v_proj"):
            dw_h = dw[sl, :]
            w0_h = w0[sl, :]
        else:  # o_proj splits across input columns
            dw_h = dw[:, sl]
            w0_h = w0[:, sl]
        rel = float(torch.linalg.norm(dw_h, ord="fro").item()) / (
            float(torch.linalg.norm(w0_h, ord="fro").item()) + 1e-8
        )
        norms.append(round(rel, 6))
    return norms


@torch.no_grad()
def analyze_weight_diff(
    model: WorldModelTransformer,
    adapter_meta: Optional[Dict[str, object]] = None,
    alpha: float = 1.0,
) -> Dict[str, object]:
    """Compute full structured weight/SVD diagnostics for an attached LoRA adapter."""
    cfg = model.cfg
    head_dim = cfg.d_model // cfg.n_heads

    layers_out: List[Dict[str, object]] = []
    all_modules: List[Dict[str, object]] = []
    all_heads: List[Dict[str, object]] = []

    for layer_idx, blk in enumerate(model.blocks):
        module_specs = [
            ("q_proj", "attn", blk.attn.q_proj),
            ("k_proj", "attn", blk.attn.k_proj),
            ("v_proj", "attn", blk.attn.v_proj),
            ("o_proj", "attn", blk.attn.o_proj),
            ("fc1", "mlp", blk.mlp.fc1),
            ("fc2", "mlp", blk.mlp.fc2),
        ]

        mod_entries: Dict[str, Dict[str, object]] = {}
        head_accum = np.zeros(cfg.n_heads, dtype=np.float64)
        attn_rels: List[float] = []
        mlp_rels: List[float] = []

        for short_name, group, mod in module_specs:
            assert isinstance(mod, LoRALinear)
            w0 = mod.base.weight.detach().float().cpu()
            base_norm = float(torch.linalg.norm(w0, ord="fro").item())

            if mod.has_adapter:
                u_d, s_d, _ = mod.fast_svd(alpha=alpha)
                s_np = s_d.numpy()
                frob = float(np.sqrt(np.sum(s_np ** 2)))
                rel = frob / (base_norm + 1e-8)
                eff_r = _effective_rank(s_np)
                align = _subspace_alignment(w0, u_d)
                sv_list = [round(float(v), 5) for v in s_np.tolist()]
            else:
                frob = 0.0
                rel = 0.0
                eff_r = 0.0
                align = 0.0
                sv_list = []

            entry: Dict[str, object] = {
                "layer": layer_idx,
                "module": short_name,
                "group": group,
                "frobenius_norm": round(frob, 6),
                "base_norm": round(base_norm, 6),
                "relative_norm": round(rel, 6),
                "effective_rank": round(eff_r, 3),
                "subspace_alignment": round(align, 4),
                "singular_values": sv_list,
                "rank": mod.r,
            }

            if group == "attn":
                attn_rels.append(rel)
                if mod.has_adapter:
                    h_norms = _per_head_relative_norms(mod, short_name, cfg.n_heads, head_dim, alpha=alpha)
                else:
                    h_norms = [0.0] * cfg.n_heads
                entry["head_relative_norms"] = h_norms
                head_accum += np.array(h_norms, dtype=np.float64) / 4.0
            else:
                mlp_rels.append(rel)

            mod_entries[short_name] = entry
            all_modules.append(entry)

        per_head_scores = [round(float(v), 6) for v in head_accum.tolist()]
        for h_idx, h_score in enumerate(per_head_scores):
            all_heads.append(
                {
                    "layer": layer_idx,
                    "head": h_idx,
                    "relative_norm": h_score,
                    "q_rel": mod_entries["q_proj"]["head_relative_norms"][h_idx],
                    "k_rel": mod_entries["k_proj"]["head_relative_norms"][h_idx],
                    "v_rel": mod_entries["v_proj"]["head_relative_norms"][h_idx],
                    "o_rel": mod_entries["o_proj"]["head_relative_norms"][h_idx],
                }
            )

        layer_rel = float(np.mean(attn_rels + mlp_rels))
        layers_out.append(
            {
                "layer": layer_idx,
                "relative_norm": round(layer_rel, 6),
                "attn_relative_norm": round(float(np.mean(attn_rels)), 6),
                "mlp_relative_norm": round(float(np.mean(mlp_rels)), 6),
                "mean_effective_rank": round(
                    float(np.mean([m["effective_rank"] for m in mod_entries.values()])), 3
                ),
                "mean_subspace_alignment": round(
                    float(np.mean([m["subspace_alignment"] for m in mod_entries.values()])), 4
                ),
                "head_scores": per_head_scores,
                "modules": mod_entries,
            }
        )

    top_modules = sorted(all_modules, key=lambda m: float(m["relative_norm"]), reverse=True)[:8]
    top_heads = sorted(all_heads, key=lambda h: float(h["relative_norm"]), reverse=True)[:8]

    return {
        "adapter": adapter_meta or {"name": "unknown"},
        "model_config": cfg.to_dict(),
        "alpha_analyzed": float(alpha),
        "layers": layers_out,
        "top_modules": top_modules,
        "top_heads": top_heads,
        "summary": {
            "mean_relative_norm": round(float(np.mean([l["relative_norm"] for l in layers_out])), 6),
            "max_layer": int(max(layers_out, key=lambda l: float(l["relative_norm"]))["layer"]),
            "attn_vs_mlp_ratio": round(
                float(np.mean([l["attn_relative_norm"] for l in layers_out]))
                / (float(np.mean([l["mlp_relative_norm"] for l in layers_out])) + 1e-8),
                3,
            ),
            "mean_effective_rank": round(
                float(np.mean([m["effective_rank"] for m in all_modules])), 3
            ),
            "mean_subspace_alignment": round(
                float(np.mean([m["subspace_alignment"] for m in all_modules])), 4
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate offline weight-diff JSON and English Patch Notes.")
    parser.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/base_world_model.pt"))
    parser.add_argument("--adapter-ckpt", type=Path, default=Path("checkpoints/adapters/low_gravity.pt"))
    parser.add_argument("--divergence-json", type=Path, default=Path("artifacts/low_gravity_divergence.json"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/low_gravity_weight_diff.json"))
    args = parser.parse_args()

    device = get_device()
    model = load_world_model(str(args.base_ckpt), device=device)
    adapter_meta = load_lora_adapter(model, str(args.adapter_ckpt), device=device)

    diff_data = analyze_weight_diff(model, adapter_meta=adapter_meta, alpha=1.0)
    divergence_data = (
        json.loads(args.divergence_json.read_text()) if args.divergence_json.exists() else None
    )

    narrator = DeterministicNarrator()
    diff_data["patch_notes"] = narrator.synthesize_model_report(diff_data, probe_divergence=divergence_data)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(diff_data, indent=2))
    print(f"[weight_diff] Wrote weight diagnostics + patch notes to {args.out}")
    print(f"  Headline: {diff_data['patch_notes']['headline']}")
    for item in diff_data["patch_notes"]["bullets"]:
        print(f"  - [{item['title']}] {item['text']}")


if __name__ == "__main__":
    main()

"""Evaluate behavioral divergence across alpha in [0.0, 0.5, 1.0, 1.5] on counterfactual probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from env.platformer import estimate_player_centroid
from env.vqvae import get_device, load_vqvae, tensor_to_frames
from model.lora import load_lora_adapter
from model.transformer import load_world_model


@torch.no_grad()
def evaluate_probes(
    base_ckpt: Path,
    adapter_ckpt: Path,
    vqvae_ckpt: Path,
    data_dir: Path,
    alphas: List[float] | None = None,
) -> Dict[str, object]:
    alphas = alphas or [0.0, 0.5, 1.0, 1.5]
    device = get_device()
    model = load_world_model(str(base_ckpt), device=device)
    adapter_meta = load_lora_adapter(model, str(adapter_ckpt), device=device)
    vqvae = load_vqvae(str(vqvae_ckpt), device=device)

    probes = np.load(data_dir / "probe_suite_tokens.npz")
    probe_meta = json.loads((data_dir / "probe_metadata.json").read_text())

    h = model.cfg.history_len
    ctx_tok = torch.from_numpy(probes["ctx_tokens"][:, -h:, :, :].astype(np.int64)).to(device)
    ctx_act = torch.from_numpy(probes["ctx_actions"][:, -h:].astype(np.int64)).to(device)
    gt_base = torch.from_numpy(probes["gt_base_tokens"].reshape(-1, 64).astype(np.int64)).to(device)
    gt_low = torch.from_numpy(probes["gt_low_tokens"].reshape(-1, 64).astype(np.int64)).to(device)

    is_divergent = np.array([m["gt_dy_shift"] != 0 for m in probe_meta], dtype=bool)
    is_control = ~is_divergent

    alpha_reports: Dict[str, Dict[str, float]] = {}
    base_centroids: List[tuple[float, float]] = []

    for alpha in alphas:
        out = model(ctx_tok, ctx_act, alpha=alpha, capture_trace=False)
        preds = out.logits.argmax(dim=-1)  # (24, 64)
        frames = tensor_to_frames(vqvae.decode_tokens(preds.view(-1, 8, 8)))
        centroids = [estimate_player_centroid(f) for f in frames]

        if alpha == 0.0:
            base_centroids = centroids

        acc_vs_base = (preds == gt_base).float().mean(dim=-1).cpu().numpy()
        acc_vs_low = (preds == gt_low).float().mean(dim=-1).cpu().numpy()
        dy_vs_base = np.array([c[1] - bc[1] for c, bc in zip(centroids, base_centroids)])

        alpha_reports[f"{alpha:.1f}"] = {
            "overall_acc_vs_base": float(acc_vs_base.mean()),
            "overall_acc_vs_low": float(acc_vs_low.mean()),
            "divergent_acc_vs_base": float(acc_vs_base[is_divergent].mean()),
            "divergent_acc_vs_low": float(acc_vs_low[is_divergent].mean()),
            "control_acc_vs_base": float(acc_vs_base[is_control].mean()),
            "mean_dy_shift_divergent_px": float(dy_vs_base[is_divergent].mean()),
            "mean_dy_shift_control_px": float(dy_vs_base[is_control].mean()),
        }

    # Multi-step closed-loop jump arc test from standing center jump (6 steps)
    jump_idx = 0  # jump_center
    rollout_dy: Dict[str, List[float]] = {}
    for alpha in (0.0, 1.0, 1.5):
        cur_tok = ctx_tok[jump_idx : jump_idx + 1].clone()  # (1, H, 8, 8)
        cur_act = ctx_act[jump_idx : jump_idx + 1].clone()  # (1, H)
        ys: List[float] = []
        for step_i in range(6):
            out = model(cur_tok, cur_act, alpha=alpha, capture_trace=False)
            pred_tok = out.logits.argmax(dim=-1).view(1, 1, 8, 8)
            frame = tensor_to_frames(vqvae.decode_tokens(pred_tok.squeeze(1)))[0]
            _, cy = estimate_player_centroid(frame)
            ys.append(round(float(cy), 2))
            cur_tok = torch.cat([cur_tok[:, 1:], pred_tok], dim=1)
            next_act = torch.zeros((1, 1), dtype=torch.long, device=device)
            cur_act = torch.cat([cur_act[:, 1:], next_act], dim=1)
        rollout_dy[f"{alpha:.1f}"] = ys

    return {
        "adapter": adapter_meta.get("name", adapter_ckpt.stem),
        "alpha_sweep": alpha_reports,
        "jump_rollout_y_trajectory": rollout_dy,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Base vs LoRA divergence on probes.")
    parser.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/base_world_model.pt"))
    parser.add_argument("--adapter-ckpt", type=Path, default=Path("checkpoints/adapters/low_gravity.pt"))
    parser.add_argument("--vqvae-ckpt", type=Path, default=Path("checkpoints/vqvae.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/low_gravity_divergence.json"))
    args = parser.parse_args()

    report = evaluate_probes(args.base_ckpt, args.adapter_ckpt, args.vqvae_ckpt, args.data_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))

    print(f"[eval] Divergence report written to {args.out}")
    for alpha_k, stats in report["alpha_sweep"].items():
        print(
            f"  alpha={alpha_k} | div_acc(base)={stats['divergent_acc_vs_base']*100:.1f}% "
            f"| div_acc(low_g)={stats['divergent_acc_vs_low']*100:.1f}% "
            f"| ctrl_acc={stats['control_acc_vs_base']*100:.1f}% "
            f"| mean_dy_div={stats['mean_dy_shift_divergent_px']:+.2f}px"
        )
    print("  6-step jump Y trajectory (lower = higher altitude):")
    for k, ys in report["jump_rollout_y_trajectory"].items():
        print(f"    alpha={k}: {ys}")


if __name__ == "__main__":
    main()

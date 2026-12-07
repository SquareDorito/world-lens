"""Pre-tokenize base, low-gravity, and counterfactual probe datasets with the frozen VQ-VAE."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from env.vqvae import get_device, load_vqvae


@torch.no_grad()
def encode_frames_array(
    model: torch.nn.Module,
    frames: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Encode arbitrary-shape (..., 64, 64, 3) uint8 array -> (..., 8, 8) uint16 token array."""
    orig_shape = frames.shape[:-3]
    flat = frames.reshape(-1, 64, 64, 3)
    out = np.zeros((flat.shape[0], 8, 8), dtype=np.uint16)

    for start in range(0, flat.shape[0], batch_size):
        end = min(flat.shape[0], start + batch_size)
        x = torch.from_numpy(flat[start:end]).permute(0, 3, 1, 2).to(device, torch.float32) / 255.0
        codes = model.encode(x).cpu().numpy().astype(np.uint16)
        out[start:end] = codes

    return out.reshape(*orig_shape, 8, 8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-tokenize episodes and probes using frozen VQ-VAE.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--vqvae", type=Path, default=Path("checkpoints/vqvae.pt"))
    args = parser.parse_args()

    device = get_device()
    model = load_vqvae(str(args.vqvae), device=device)

    for split_name in ("base_episodes", "low_gravity_episodes"):
        src = np.load(args.data_dir / f"{split_name}.npz")
        tokens = encode_frames_array(model, src["frames"], device)
        out_path = args.data_dir / f"{split_name}_tokens.npz"
        np.savez_compressed(out_path, tokens=tokens, actions=src["actions"])
        print(f"[tokenize] {split_name}: frames={src['frames'].shape} -> tokens={tokens.shape} ({out_path})")

    probes = np.load(args.data_dir / "probe_suite.npz")
    ctx_tokens = encode_frames_array(model, probes["ctx_frames"], device)
    gt_base_tokens = encode_frames_array(model, probes["gt_base_next"], device)
    gt_low_tokens = encode_frames_array(model, probes["gt_low_next"], device)

    probe_out = {
        "ctx_tokens": ctx_tokens,
        "ctx_actions": probes["ctx_actions"],
        "gt_base_tokens": gt_base_tokens,
        "gt_low_tokens": gt_low_tokens,
    }
    for k in probes.files:
        if k.startswith("mask_"):
            probe_out[k] = probes[k]

    np.savez_compressed(args.data_dir / "probe_suite_tokens.npz", **probe_out)
    print(f"[tokenize] probe_suite: ctx_tokens={ctx_tokens.shape}")


if __name__ == "__main__":
    main()

"""Train the strictly-patchwise 8x8 EMA VQ-VAE on the union of Base and Low-Gravity states."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from env.platformer import _STATIC_BG
from env.vqvae import VQVAE, VQVAEConfig, compute_psnr, get_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Train patchwise 8x8 EMA VQ-VAE tokenizer.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/vqvae.pt"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = get_device()
    print(f"[vqvae] Training on device={device}")

    base_frames = np.load(args.data_dir / "base_episodes.npz")["frames"].reshape(-1, 64, 64, 3)
    low_frames = np.load(args.data_dir / "low_gravity_episodes.npz")["frames"].reshape(-1, 64, 64, 3)

    # Deduplicate reachable frames across Base + Low-Gravity
    combined = np.concatenate([base_frames, low_frames], axis=0)
    seen: dict[bytes, int] = {}
    for i in range(len(combined)):
        key = combined[i].tobytes()
        if key not in seen:
            seen[key] = i
    all_frames = combined[list(seen.values())]
    rng.shuffle(all_frames)
    print(f"[vqvae] Deduplicated {len(combined)} -> {len(all_frames)} unique reachable frames")

    split = int(len(all_frames) * 0.90)
    train_t = torch.from_numpy(all_frames[:split]).permute(0, 3, 1, 2).contiguous()
    val_t = torch.from_numpy(all_frames[split:]).permute(0, 3, 1, 2).contiguous()

    train_loader = DataLoader(TensorDataset(train_t), batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(val_t), batch_size=args.batch_size, shuffle=False)

    # Precompute static background tensor so player pixels get higher weight during reconstruction
    bg_t = torch.from_numpy(_STATIC_BG).permute(2, 0, 1).unsqueeze(0).to(device, torch.float32) / 255.0

    cfg = VQVAEConfig()
    model = VQVAE(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-4)

    t0 = time.perf_counter()
    best_psnr = -1.0
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for (batch_u8,) in train_loader:
            x = batch_u8.to(device=device, dtype=torch.float32) / 255.0
            recon, _, commit_loss, _ = model(x)

            # Weight foreground (player) pixels higher so sprite detail stays razor-sharp
            fg_mask = ((x - bg_t).abs().mean(dim=1, keepdim=True) > 0.02).float()
            weights = 1.0 + 14.0 * fg_mask
            mse = ((recon - x).pow(2) * weights).mean()
            l1 = ((recon - x).abs() * weights).mean()
            loss = mse + 0.15 * l1 + commit_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())

        scheduler.step()

        model.eval()
        val_mse_sum = 0.0
        val_count = 0
        used_codes = set()
        with torch.no_grad():
            for (batch_u8,) in val_loader:
                x = batch_u8.to(device=device, dtype=torch.float32) / 255.0
                recon, indices, _, _ = model(x)
                val_mse_sum += float(F.mse_loss(recon, x, reduction="sum").item())
                val_count += x.numel()
                used_codes.update(indices.unique().cpu().tolist())

        val_mse = val_mse_sum / max(1, val_count)
        val_psnr = float(-10.0 * np.log10(max(val_mse, 1e-10)))
        util = len(used_codes) / cfg.num_embeddings

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"[vqvae] Epoch {epoch:02d}/{args.epochs} | "
                f"train_loss={total_loss / len(train_loader):.5f} | "
                f"val_psnr={val_psnr:.2f} dB | codebook_util={util * 100:.1f}% "
                f"({time.perf_counter() - t0:.1f}s)"
            )

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(
                {
                    "config": cfg.to_dict(),
                    "state_dict": model.state_dict(),
                    "metrics": {
                        "val_psnr_db": val_psnr,
                        "codebook_utilization": util,
                        "num_used_codes": len(used_codes),
                    },
                },
                args.out,
            )

    ckpt = torch.load(args.out, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        sample_b = torch.from_numpy(base_frames[:512]).permute(0, 3, 1, 2).to(device, torch.float32) / 255.0
        sample_l = torch.from_numpy(low_frames[:512]).permute(0, 3, 1, 2).to(device, torch.float32) / 255.0
        psnr_base = compute_psnr(model(sample_b)[0], sample_b)
        psnr_low = compute_psnr(model(sample_l)[0], sample_l)

    print(
        f"[vqvae] Saved best checkpoint to {args.out} | "
        f"best_val_psnr={best_psnr:.2f} dB | base_psnr={psnr_base:.2f} dB | low_g_psnr={psnr_low:.2f} dB"
    )


if __name__ == "__main__":
    main()

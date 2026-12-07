"""Post-train a rank-r LoRA adapter on an isolated physics rule shift (default: low_gravity)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from env.platformer import PHYSICS_PRESETS
from env.vqvae import get_device
from model.lora import LORA_TARGET_MODULES, attach_lora, save_lora_adapter
from model.train_base import (
    TransitionWindowDataset,
    _autocast_ctx,
    _lr_for_step,
    weighted_next_frame_loss,
)
from model.transformer import WorldModelTransformer, load_world_model


@torch.no_grad()
def evaluate_lora(
    model: WorldModelTransformer,
    loader: DataLoader,
    device: torch.device,
    alpha: float = 1.0,
    max_batches: int = 20,
) -> Tuple[float, float, float]:
    model.eval()
    total_correct = 0
    total_tokens = 0
    changed_correct = 0
    changed_tokens = 0
    loss_sum = 0.0
    n_batches = 0

    for hist_tok, hist_act, target in loader:
        hist_tok = hist_tok.to(device)
        hist_act = hist_act.to(device)
        target = target.to(device)

        with _autocast_ctx(device):
            out = model(hist_tok, hist_act, alpha=alpha, capture_trace=False)
        loss = weighted_next_frame_loss(out.logits, target, hist_tok[:, -1, :])
        loss_sum += float(loss.item())
        n_batches += 1

        preds = out.logits.argmax(dim=-1)
        eq = preds == target
        total_correct += int(eq.sum().item())
        total_tokens += target.numel()

        changed = target != hist_tok[:, -1, :]
        changed_correct += int((eq & changed).sum().item())
        changed_tokens += int(changed.sum().item())

        if n_batches >= max_batches:
            break

    return (
        loss_sum / max(1, n_batches),
        total_correct / max(1, total_tokens),
        changed_correct / max(1, changed_tokens),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-train LoRA adapter on shifted physics.")
    parser.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/base_world_model.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/low_gravity_episodes_tokens.npz"))
    parser.add_argument("--adapter-name", type=str, default="low_gravity")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/adapters/low_gravity.pt"))
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lora-scale", type=float, default=16.0)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    print(f"[lora] Post-training '{args.adapter_name}' on device={device} (r={args.rank}, steps={args.max_steps})")

    model = load_world_model(str(args.base_ckpt), device=device)
    trainable = attach_lora(model, r=args.rank, lora_scale=args.lora_scale, freeze_base=True)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[lora] Trainable LoRA params={trainable:,} / {total_params:,} ({100.0 * trainable / total_params:.2f}%)")

    raw = np.load(args.data)
    tokens = raw["tokens"]
    actions = raw["actions"]

    n_train = int(len(tokens) * 0.90)
    h = model.cfg.history_len
    train_ds = TransitionWindowDataset(tokens[:n_train], actions[:n_train], h, token_noise_prob=0.01)
    val_ds = TransitionWindowDataset(tokens[n_train:], actions[n_train:], h, token_noise_prob=0.0)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    # Baseline check: frozen base model (alpha=0.0) on shifted validation set
    base_loss, base_acc, base_chg = evaluate_lora(model, val_loader, device, alpha=0.0)
    print(
        f"[lora] Baseline (alpha=0.0 on shifted val): "
        f"loss={base_loss:.4f} | acc={base_acc * 100:.2f}% | changed_patch_acc={base_chg * 100:.2f}%"
    )

    lora_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    t0 = time.perf_counter()
    best_chg = -1.0
    step = 0
    running_loss = 0.0
    running_n = 0

    physics_cfg = PHYSICS_PRESETS.get(args.adapter_name)
    metadata = {
        "name": args.adapter_name,
        "title": "Low Gravity (g: 2 -> 1)" if args.adapter_name == "low_gravity" else args.adapter_name,
        "description": (
            "Halves vertical gravitational acceleration from 2 px/step^2 to 1 px/step^2 "
            "while preserving horizontal movement, collisions, and visual sprites."
            if args.adapter_name == "low_gravity"
            else f"Isolated physics rule shift: {args.adapter_name}"
        ),
        "rank": args.rank,
        "lora_scale": args.lora_scale,
        "target_modules": list(LORA_TARGET_MODULES),
        "physics_shift": physics_cfg.to_dict() if physics_cfg else {},
        "trainable_params": trainable,
        "base_shifted_val_changed_acc": base_chg,
    }

    while step < args.max_steps:
        for hist_tok, hist_act, target in train_loader:
            if step >= args.max_steps:
                break
            model.train()
            lr = _lr_for_step(step, args.max_steps, args.lr, warmup_steps=40)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            hist_tok = hist_tok.to(device)
            hist_act = hist_act.to(device)
            target = target.to(device)

            with _autocast_ctx(device):
                out = model(hist_tok, hist_act, alpha=1.0, capture_trace=False)
                loss = weighted_next_frame_loss(out.logits, target, hist_tok[:, -1, :])

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            running_n += 1
            step += 1

            if step == 1 or step % args.eval_every == 0 or step == args.max_steps:
                val_loss, val_acc, val_chg = evaluate_lora(model, val_loader, device, alpha=1.0)
                print(
                    f"[lora] Step {step:04d}/{args.max_steps} | "
                    f"train_loss={running_loss / max(1, running_n):.4f} | val_loss={val_loss:.4f} | "
                    f"val_acc={val_acc * 100:.2f}% | changed_patch_acc={val_chg * 100:.2f}% "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
                running_loss = 0.0
                running_n = 0

                if val_chg > best_chg:
                    best_chg = val_chg
                    metadata["metrics"] = {
                        "step": step,
                        "val_loss": val_loss,
                        "val_token_acc": val_acc,
                        "val_changed_patch_acc": val_chg,
                    }
                    save_lora_adapter(model, args.out, metadata=metadata)

    print(f"[lora] Saved best adapter to {args.out} | best_changed_patch_acc={best_chg * 100:.2f}%")


if __name__ == "__main__":
    main()

"""Train the Base Spatiotemporal World Model on Standard Physics episodes."""

from __future__ import annotations

import argparse
import contextlib
import math
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from env.vqvae import get_device
from model.transformer import WorldModelConfig, WorldModelTransformer


class TransitionWindowDataset(Dataset):
    """Extracts (hist_tokens[H, 64], hist_actions[H], target_tokens[64]) windows from episodes."""

    def __init__(
        self,
        tokens: np.ndarray,  # (N, T+1, 8, 8)
        actions: np.ndarray,  # (N, T)
        history_len: int,
        token_noise_prob: float = 0.0,
        vocab_size: int = 256,
    ) -> None:
        self.tokens = tokens.reshape(tokens.shape[0], tokens.shape[1], -1).astype(np.int64)
        self.actions = actions.astype(np.int64)
        self.history_len = history_len
        self.token_noise_prob = token_noise_prob
        self.vocab_size = vocab_size

        n_ep, t_total = actions.shape
        self.index: list[Tuple[int, int]] = [
            (ep, t) for ep in range(n_ep) for t in range(history_len - 1, t_total)
        ]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ep, t = self.index[idx]
        start = t - self.history_len + 1
        hist_tok = torch.from_numpy(self.tokens[ep, start : t + 1].copy())
        hist_act = torch.from_numpy(self.actions[ep, start : t + 1].copy())
        target = torch.from_numpy(self.tokens[ep, t + 1].copy())

        if self.token_noise_prob > 0.0:
            noise_mask = torch.rand(hist_tok.shape) < self.token_noise_prob
            if noise_mask.any():
                rand_toks = torch.randint(0, self.vocab_size, hist_tok.shape)
                hist_tok = torch.where(noise_mask, rand_toks, hist_tok)

        return hist_tok, hist_act, target


def _autocast_ctx(device: torch.device):
    if device.type == "mps":
        return torch.autocast(device_type="mps", dtype=torch.float16)
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def weighted_next_frame_loss(
    logits: torch.Tensor,  # (B, 64, V)
    target: torch.Tensor,  # (B, 64)
    last_frame: torch.Tensor,  # (B, 64)
    change_weight: float = 6.0,
) -> torch.Tensor:
    """Cross-entropy emphasizing patches that changed from frame_t -> frame_{t+1}."""
    logits_f = logits.float()
    ce = F.cross_entropy(logits_f.reshape(-1, logits_f.size(-1)), target.reshape(-1), reduction="none")
    ce = ce.view_as(target)
    changed = (target != last_frame).float()
    weights = 1.0 + (change_weight - 1.0) * changed
    return (ce * weights).sum() / weights.sum()


@torch.no_grad()
def evaluate(
    model: WorldModelTransformer,
    loader: DataLoader,
    device: torch.device,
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
            out = model(hist_tok, hist_act, alpha=0.0, capture_trace=False)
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


@torch.no_grad()
def benchmark_inference(model: WorldModelTransformer, device: torch.device, runs: int = 30) -> float:
    model.eval()
    c = model.cfg
    hist_tok = torch.zeros((2, c.history_len, c.patches_per_frame), dtype=torch.long, device=device)
    hist_act = torch.zeros((2, c.history_len), dtype=torch.long, device=device)

    for _ in range(5):
        _ = model(hist_tok, hist_act, alpha=0.0, capture_trace=False)
    if device.type == "mps":
        torch.mps.synchronize()

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(hist_tok, hist_act, alpha=0.0, capture_trace=False)
    if device.type == "mps":
        torch.mps.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / runs


def _lr_for_step(step: int, max_steps: int, base_lr: float, warmup_steps: int = 60) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Base Spatiotemporal World Model.")
    parser.add_argument("--data", type=Path, default=Path("data/base_episodes_tokens.npz"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/base_world_model.pt"))
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    print(f"[base-wm] Training on device={device} (max_steps={args.max_steps}, B={args.batch_size})")

    raw = np.load(args.data)
    tokens = raw["tokens"]
    actions = raw["actions"]

    n_train = int(len(tokens) * 0.92)
    cfg = WorldModelConfig()

    train_ds = TransitionWindowDataset(
        tokens[:n_train], actions[:n_train], cfg.history_len, token_noise_prob=0.01, vocab_size=cfg.vocab_size
    )
    val_ds = TransitionWindowDataset(
        tokens[n_train:], actions[n_train:], cfg.history_len, token_noise_prob=0.0, vocab_size=cfg.vocab_size
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = WorldModelTransformer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[base-wm] Params={n_params / 1e6:.2f}M | seq_len={cfg.seq_len} | "
        f"train_windows={len(train_ds)} | val_windows={len(val_ds)}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    best_changed_acc = -1.0
    step = 0
    running_loss = 0.0
    running_n = 0

    while step < args.max_steps:
        for hist_tok, hist_act, target in train_loader:
            if step >= args.max_steps:
                break
            model.train()
            lr = _lr_for_step(step, args.max_steps, args.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            hist_tok = hist_tok.to(device)
            hist_act = hist_act.to(device)
            target = target.to(device)

            with _autocast_ctx(device):
                out = model(hist_tok, hist_act, alpha=0.0, capture_trace=False)
                loss = weighted_next_frame_loss(out.logits, target, hist_tok[:, -1, :])

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            running_n += 1
            step += 1

            if step == 1 or step % args.eval_every == 0 or step == args.max_steps:
                val_loss, val_acc, val_chg_acc = evaluate(model, val_loader, device)
                print(
                    f"[base-wm] Step {step:04d}/{args.max_steps} | "
                    f"train_loss={running_loss / max(1, running_n):.4f} | val_loss={val_loss:.4f} | "
                    f"val_acc={val_acc * 100:.2f}% | changed_patch_acc={val_chg_acc * 100:.2f}% "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
                running_loss = 0.0
                running_n = 0

                if val_chg_acc > best_changed_acc:
                    best_changed_acc = val_chg_acc
                    torch.save(
                        {
                            "config": cfg.to_dict(),
                            "state_dict": model.state_dict(),
                            "metrics": {
                                "step": step,
                                "val_loss": val_loss,
                                "val_token_acc": val_acc,
                                "val_changed_patch_acc": val_chg_acc,
                            },
                        },
                        args.out,
                    )

    ms_per_frame = benchmark_inference(model, device)
    print(
        f"[base-wm] Saved best checkpoint to {args.out} | "
        f"best_changed_patch_acc={best_changed_acc * 100:.2f}% | "
        f"batched B=2 latency={ms_per_frame:.2f} ms/frame"
    )


if __name__ == "__main__":
    main()

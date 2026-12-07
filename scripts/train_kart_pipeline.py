"""End-to-end training, interpretability, and ONNX export pipeline for Mario Kart (MK64 -> MK8D)."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from env.collect_kart import main as collect_kart_main
from env.kart import (
    KART_ACTION_DRIFT_L,
    KART_ACTION_GAS,
    KART_NUM_ACTIONS,
    MK8D_PHYSICS,
    _TRACK_BG,
    estimate_kart_centroid,
)
from env.tokenize_datasets import encode_frames_array
from env.vqvae import VQVAE, VQVAEConfig, compute_psnr, get_device, load_vqvae, tensor_to_frames
from interp.narrator import DeterministicNarrator
from interp.weight_diff import analyze_weight_diff
from model.lora import LORA_TARGET_MODULES, attach_lora, load_lora_adapter, save_lora_adapter
from model.train_base import (
    TransitionWindowDataset,
    _autocast_ctx,
    _lr_for_step,
    evaluate,
    weighted_next_frame_loss,
)
from model.train_lora import evaluate_lora
from model.transformer import WorldModelConfig, WorldModelTransformer, load_world_model
from scripts.export_web_onnx import (
    TracedWorldModelONNX,
    VQVAEDecodeONNX,
    VQVAEEncodeONNX,
    _export_single_file,
)
from server.session import frame_to_data_url


def train_kart_vqvae(data_dir: Path, out_ckpt: Path, epochs: int = 100, batch_size: int = 64, lr: float = 2e-3) -> None:
    torch.manual_seed(77)
    rng = np.random.default_rng(77)
    device = get_device()
    print(f"[kart-vqvae] Training on {device}")

    mk64_f = np.load(data_dir / "base_episodes.npz")["frames"].reshape(-1, 64, 64, 3)
    mk8d_f = np.load(data_dir / "mk8d_episodes.npz")["frames"].reshape(-1, 64, 64, 3)

    # Sample balanced 6,000 frames across both eras (rich coverage of kart positions, angles, sparks)
    n1 = min(len(mk64_f), 3500)
    n2 = min(len(mk8d_f), 2500)
    all_frames = np.concatenate(
        [
            mk64_f[rng.choice(len(mk64_f), n1, replace=False)],
            mk8d_f[rng.choice(len(mk8d_f), n2, replace=False)],
        ],
        axis=0,
    )
    rng.shuffle(all_frames)

    split = int(len(all_frames) * 0.90)
    train_t = torch.from_numpy(all_frames[:split]).permute(0, 3, 1, 2).contiguous()
    val_t = torch.from_numpy(all_frames[split:]).permute(0, 3, 1, 2).contiguous()

    train_loader = DataLoader(TensorDataset(train_t), batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(val_t), batch_size=batch_size, shuffle=False)
    bg_t = torch.from_numpy(_TRACK_BG).permute(2, 0, 1).unsqueeze(0).to(device, torch.float32) / 255.0

    cfg = VQVAEConfig()
    model = VQVAE(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    best_psnr = -1.0
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        for (bu8,) in train_loader:
            x = bu8.to(device=device, dtype=torch.float32) / 255.0
            recon, _, commit_loss, _ = model(x)
            fg_mask = ((x - bg_t).abs().mean(dim=1, keepdim=True) > 0.025).float()
            weights = 1.0 + 16.0 * fg_mask
            loss = ((recon - x).pow(2) * weights).mean() + 0.15 * ((recon - x).abs() * weights).mean() + commit_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        val_mse_sum, val_cnt = 0.0, 0
        used = set()
        with torch.no_grad():
            for (bu8,) in val_loader:
                x = bu8.to(device=device, dtype=torch.float32) / 255.0
                recon, idx, _, _ = model(x)
                val_mse_sum += float(F.mse_loss(recon, x, reduction="sum").item())
                val_cnt += x.numel()
                used.update(idx.unique().cpu().tolist())
        val_psnr = float(-10.0 * np.log10(max(val_mse_sum / max(1, val_cnt), 1e-10)))
        util = len(used) / cfg.num_embeddings

        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(f"[kart-vqvae] Epoch {epoch:03d}/{epochs} | val_psnr={val_psnr:.2f} dB | util={util*100:.1f}% ({time.perf_counter()-t0:.1f}s)")
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), "metrics": {"val_psnr_db": val_psnr, "codebook_utilization": util}}, out_ckpt)

    print(f"[kart-vqvae] Saved {out_ckpt} (best_val_psnr={best_psnr:.2f} dB)")


def tokenize_kart(data_dir: Path, vqvae_ckpt: Path) -> None:
    device = get_device()
    vq = load_vqvae(str(vqvae_ckpt), device=device)
    for name in ("base_episodes", "mk8d_episodes"):
        raw = np.load(data_dir / f"{name}.npz")
        tok = encode_frames_array(vq, raw["frames"], device)
        np.savez_compressed(data_dir / f"{name}_tokens.npz", tokens=tok, actions=raw["actions"])
        print(f"[kart-tok] {name}: {tok.shape}")

    probes = np.load(data_dir / "probe_suite.npz")
    out = {
        "ctx_tokens": encode_frames_array(vq, probes["ctx_frames"], device),
        "ctx_actions": probes["ctx_actions"],
        "gt_base_tokens": encode_frames_array(vq, probes["gt_base_next"], device),
        "gt_low_tokens": encode_frames_array(vq, probes["gt_low_next"], device),
    }
    for k in probes.files:
        if k.startswith("mask_"):
            out[k] = probes[k]
    np.savez_compressed(data_dir / "probe_suite_tokens.npz", **out)
    print(f"[kart-tok] probe_suite: {out['ctx_tokens'].shape}")


def train_kart_base(data_dir: Path, out_ckpt: Path, max_steps: int = 1600, batch_size: int = 64, lr: float = 1.2e-3) -> None:
    torch.manual_seed(77)
    device = get_device()
    raw = np.load(data_dir / "base_episodes_tokens.npz")
    tokens, actions = raw["tokens"], raw["actions"]

    n_train = int(len(tokens) * 0.92)
    cfg = WorldModelConfig(num_actions=KART_NUM_ACTIONS)
    train_ds = TransitionWindowDataset(tokens[:n_train], actions[:n_train], cfg.history_len, token_noise_prob=0.01)
    val_ds = TransitionWindowDataset(tokens[n_train:], actions[n_train:], cfg.history_len, token_noise_prob=0.0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = WorldModelTransformer(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    best_chg = -1.0
    step, run_loss, run_n = 0, 0.0, 0
    t0 = time.perf_counter()

    while step < max_steps:
        for ht, ha, tgt in train_loader:
            if step >= max_steps:
                break
            model.train()
            for pg in opt.param_groups:
                pg["lr"] = _lr_for_step(step, max_steps, lr)
            ht, ha, tgt = ht.to(device), ha.to(device), tgt.to(device)
            with _autocast_ctx(device):
                out = model(ht, ha, alpha=0.0, capture_trace=False)
                loss = weighted_next_frame_loss(out.logits, tgt, ht[:, -1, :])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            run_loss += float(loss.item())
            run_n += 1
            step += 1
            if step == 1 or step % 200 == 0 or step == max_steps:
                vl, va, vc = evaluate(model, val_loader, device)
                print(
                    f"[kart-base] Step {step:04d}/{max_steps} | loss={run_loss/max(1,run_n):.4f} | "
                    f"val_acc={va*100:.2f}% | chg_acc={vc*100:.2f}% ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
                run_loss, run_n = 0.0, 0
                if vc > best_chg:
                    best_chg = vc
                    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), "metrics": {"val_token_acc": va, "val_changed_patch_acc": vc}}, out_ckpt)
    print(f"[kart-base] Saved {out_ckpt} (best_chg_acc={best_chg*100:.2f}%)")


def train_kart_lora(data_dir: Path, base_ckpt: Path, out_adapter: Path, max_steps: int = 900, batch_size: int = 64, lr: float = 1.5e-3) -> None:
    torch.manual_seed(177)
    device = get_device()
    model = load_world_model(str(base_ckpt), device=device)
    trainable = attach_lora(model, r=8, lora_scale=16.0, freeze_base=True)

    raw = np.load(data_dir / "mk8d_episodes_tokens.npz")
    tokens, actions = raw["tokens"], raw["actions"]
    n_train = int(len(tokens) * 0.90)
    h = model.cfg.history_len
    train_ds = TransitionWindowDataset(tokens[:n_train], actions[:n_train], h, token_noise_prob=0.01)
    val_ds = TransitionWindowDataset(tokens[n_train:], actions[n_train:], h, token_noise_prob=0.0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    _, base_acc, base_chg = evaluate_lora(model, val_loader, device, alpha=0.0)
    print(f"[kart-lora] Base MK64 on MK8D val: acc={base_acc*100:.2f}% | chg_acc={base_chg*100:.2f}%")

    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    meta = {
        "name": "mk8d",
        "title": "N64 MK64 → Switch MK8D",
        "description": "Shifts 1996 Mario Kart 64 slippery oversteer & harsh off-road drag to 2017 Switch MK8 Deluxe rail-carving drift grip and mini-turbo bursts.",
        "rank": 8,
        "lora_scale": 16.0,
        "target_modules": list(LORA_TARGET_MODULES),
        "physics_shift": MK8D_PHYSICS.to_dict(),
        "trainable_params": trainable,
    }

    best_chg = -1.0
    step, run_loss, run_n = 0, 0.0, 0
    t0 = time.perf_counter()
    while step < max_steps:
        for ht, ha, tgt in train_loader:
            if step >= max_steps:
                break
            model.train()
            for pg in opt.param_groups:
                pg["lr"] = _lr_for_step(step, max_steps, lr, warmup_steps=40)
            ht, ha, tgt = ht.to(device), ha.to(device), tgt.to(device)
            with _autocast_ctx(device):
                out = model(ht, ha, alpha=1.0, capture_trace=False)
                loss = weighted_next_frame_loss(out.logits, tgt, ht[:, -1, :])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            scaler.step(opt)
            scaler.update()

            run_loss += float(loss.item())
            run_n += 1
            step += 1
            if step == 1 or step % 200 == 0 or step == max_steps:
                vl, va, vc = evaluate_lora(model, val_loader, device, alpha=1.0)
                print(
                    f"[kart-lora] Step {step:04d}/{max_steps} | loss={run_loss/max(1,run_n):.4f} | "
                    f"val_acc={va*100:.2f}% | chg_acc={vc*100:.2f}% ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
                run_loss, run_n = 0.0, 0
                if vc > best_chg:
                    best_chg = vc
                    meta["metrics"] = {"val_token_acc": va, "val_changed_patch_acc": vc}
                    save_lora_adapter(model, out_adapter, metadata=meta)
    print(f"[kart-lora] Saved {out_adapter} (best_chg_acc={best_chg*100:.2f}%)")


@torch.no_grad()
def analyze_and_export_kart(
    data_dir: Path,
    ckpt_dir: Path,
    artifacts_dir: Path,
    web_public: Path,
) -> None:
    cpu = torch.device("cpu")
    vq = load_vqvae(str(ckpt_dir / "vqvae.pt"), device=cpu).eval()
    model = load_world_model(str(ckpt_dir / "base_world_model.pt"), device=cpu).eval()
    adapter_meta = load_lora_adapter(model, str(ckpt_dir / "adapters/mk8d.pt"), device=cpu)

    # 1. Counterfactual divergence eval on 20 racing probes
    probes = np.load(data_dir / "probe_suite_tokens.npz")
    probe_meta = json.loads((data_dir / "probe_metadata.json").read_text())
    h = model.cfg.history_len
    ctx_tok = torch.from_numpy(probes["ctx_tokens"][:, -h:].astype(np.int64))
    ctx_act = torch.from_numpy(probes["ctx_actions"][:, -h:].astype(np.int64))
    gt_base = torch.from_numpy(probes["gt_base_tokens"].reshape(-1, 64).astype(np.int64))
    gt_8d = torch.from_numpy(probes["gt_low_tokens"].reshape(-1, 64).astype(np.int64))

    is_div = np.array([m["gt_dy_shift"] > 0 for m in probe_meta], dtype=bool)
    is_ctrl = ~is_div

    alpha_reports = {}
    base_centroids = []
    for alpha in (0.0, 0.5, 1.0, 1.5):
        preds = model(ctx_tok, ctx_act, alpha=alpha).logits.argmax(dim=-1)
        frames = tensor_to_frames(vq.decode_tokens(preds.view(-1, 8, 8)))
        centroids = [estimate_kart_centroid(f) for f in frames]
        if alpha == 0.0:
            base_centroids = centroids
        acc_b = (preds == gt_base).float().mean(dim=-1).numpy()
        acc_8 = (preds == gt_8d).float().mean(dim=-1).numpy()
        dists = np.array([math.hypot(c[0] - bc[0], c[1] - bc[1]) for c, bc in zip(centroids, base_centroids)])
        alpha_reports[f"{alpha:.1f}"] = {
            "overall_acc_vs_base": float(acc_b.mean()),
            "overall_acc_vs_low": float(acc_8.mean()),
            "divergent_acc_vs_base": float(acc_b[is_div].mean()),
            "divergent_acc_vs_low": float(acc_8[is_div].mean()),
            "control_acc_vs_base": float(acc_b[is_ctrl].mean()),
            "mean_dy_shift_divergent_px": float(-dists[is_div].mean()),
            "mean_dy_shift_control_px": float(dists[is_ctrl].mean()),
        }

    # 6-step cornering rollout from drift_br_corner (index 0)
    corner_traj = {}
    for alpha in (0.0, 1.0, 1.5):
        ct = ctx_tok[0:1].clone()
        ca = ctx_act[0:1].clone()
        pts = []
        seq = [KART_ACTION_DRIFT_L, KART_ACTION_DRIFT_L, KART_ACTION_GAS, KART_ACTION_GAS, KART_ACTION_GAS]
        for a_next in seq:
            pred = model(ct, ca, alpha=alpha).logits.argmax(dim=-1).view(1, 1, 8, 8)
            fr = tensor_to_frames(vq.decode_tokens(pred.squeeze(1)))[0]
            cx, cy = estimate_kart_centroid(fr)
            pts.append([round(cx, 1), round(cy, 1)])
            ct = torch.cat([ct[:, 1:], pred], dim=1)
            ca = torch.cat([ca[:, 1:], torch.tensor([[a_next]], dtype=torch.long)], dim=1)
        corner_traj[f"{alpha:.1f}"] = pts

    div_report = {"adapter": "mk8d", "alpha_sweep": alpha_reports, "corner_rollout_xy": corner_traj}
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "mk8d_divergence.json").write_text(json.dumps(div_report, indent=2))

    # 2. Offline Weight Diff + Patch Notes
    wdiff = analyze_weight_diff(model, adapter_meta=adapter_meta, alpha=1.0)
    wdiff["patch_notes"] = DeterministicNarrator().synthesize_model_report(wdiff, probe_divergence=div_report)
    (artifacts_dir / "mk8d_weight_diff.json").write_text(json.dumps(wdiff, indent=2))
    print(f"[kart-interp] Headline: {wdiff['patch_notes']['headline']}")

    # 3. Export browser-ready ONNX graphs + static JSON into web/public/models/kart/ & web/public/data/kart/
    models_out = web_public / "models/kart"
    data_out = web_public / "data/kart"
    data_out.mkdir(parents=True, exist_ok=True)

    wm_wrap = TracedWorldModelONNX(model).eval()
    enc_wrap = VQVAEEncodeONNX(vq).eval()
    dec_wrap = VQVAEDecodeONNX(vq).eval()

    _export_single_file(
        wm_wrap,
        (torch.zeros((2, h, 64), dtype=torch.long), torch.zeros((2, h), dtype=torch.long), torch.tensor([0.0, 1.0], dtype=torch.float32)),
        models_out / "world_model_traced.onnx",
        ["hist_tokens", "hist_actions", "alpha"],
        ["base_tokens", "post_tokens", "residual_deltas", "kl_curve", "kl_max_curve", "lens_base_tokens", "lens_post_tokens", "attn_q_to_t", "attn_q_to_tm1"],
    )
    _export_single_file(
        enc_wrap,
        (torch.zeros((1, 64, 64, 3), dtype=torch.uint8),),
        models_out / "vqvae_encode.onnx",
        ["frame_rgb"],
        ["tokens"],
    )
    _export_single_file(
        dec_wrap,
        (torch.zeros((2, 8, 8), dtype=torch.long),),
        models_out / "vqvae_decode.onnx",
        ["tokens"],
        ["frames_rgb"],
        dynamic_axes={"tokens": {0: "batch"}, "frames_rgb": {0: "batch"}},
    )

    (data_out / "weight_diff.json").write_text(json.dumps(wdiff))
    raw_frames = np.load(data_dir / "probe_suite.npz")
    probes_bundle = []
    for m in probe_meta:
        idx = int(m["index"])
        probes_bundle.append(
            {
                "index": idx,
                "id": m["id"],
                "category": m["category"],
                "title": m["title"],
                "description": m["description"],
                "gt_dy_shift": m["gt_dy_shift"],
                "cur_state": m["cur_state"],
                "ctx_tokens": probes["ctx_tokens"][idx, -h:].astype(int).tolist(),
                "ctx_actions": probes["ctx_actions"][idx, -h:].astype(int).tolist(),
                "masks_t": {k.removeprefix("mask_t_"): raw_frames[k][idx].astype(int).tolist() for k in raw_frames.files if k.startswith("mask_t_")},
                "masks_tm1": {k.removeprefix("mask_tm1_"): raw_frames[k][idx].astype(int).tolist() for k in raw_frames.files if k.startswith("mask_tm1_")},
                "thumbnail": frame_to_data_url(raw_frames["ctx_frames"][idx, -1]),
            }
        )
    (data_out / "probes.json").write_text(json.dumps(probes_bundle))
    print(f"[kart-onnx] Exported ONNX + static data to {models_out} & {data_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Full Mario Kart (MK64 -> MK8D) training & ONNX pipeline.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/kart"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/kart"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/kart"))
    parser.add_argument("--web-public", type=Path, default=Path("web/public"))
    parser.add_argument("--vqvae-epochs", type=int, default=100)
    parser.add_argument("--base-steps", type=int, default=1600)
    parser.add_argument("--lora-steps", type=int, default=900)
    args = parser.parse_args()

    # Step 1: Collect full MK64 & MK8D datasets
    import sys
    sys.argv = ["env.collect_kart", "--out-dir", str(args.data_dir)]
    collect_kart_main()

    # Step 2: Train VQ-VAE & tokenize
    train_kart_vqvae(args.data_dir, args.ckpt_dir / "vqvae.pt", epochs=args.vqvae_epochs)
    tokenize_kart(args.data_dir, args.ckpt_dir / "vqvae.pt")

    # Step 3: Train MK64 Base World Model
    train_kart_base(args.data_dir, args.ckpt_dir / "base_world_model.pt", max_steps=args.base_steps)

    # Step 4: Post-train Switch MK8D LoRA Adapter
    train_kart_lora(args.data_dir, args.ckpt_dir / "base_world_model.pt", args.ckpt_dir / "adapters/mk8d.pt", max_steps=args.lora_steps)

    # Step 5: Analyze weight diff & export browser ONNX
    analyze_and_export_kart(args.data_dir, args.ckpt_dir, args.artifacts_dir, args.web_public)


if __name__ == "__main__":
    main()

"""Milestone 2 verification: causality mask, trace parity, and (when checkpoint exists) accuracy/speed."""

from pathlib import Path

import numpy as np
import pytest
import torch

from env.vqvae import get_device
from model.train_base import benchmark_inference
from model.transformer import WorldModelConfig, WorldModelTransformer, build_spatiotemporal_mask, load_world_model


def test_spatiotemporal_causality_mask() -> None:
    cfg = WorldModelConfig()
    mask = build_spatiotemporal_mask(cfg)
    assert mask.shape == (cfg.seq_len, cfg.seq_len)

    s0 = slice(0, cfg.patches_per_frame)
    a0 = cfg.patches_per_frame
    assert not mask[s0, a0:].any()
    assert mask[s0, s0].all()
    assert mask[a0, : a0 + 1].all()
    assert not mask[a0, a0 + 1 :].any()

    q_start = cfg.history_tokens
    assert mask[q_start:, :].all()


def test_trace_capture_matches_fast_path() -> None:
    cfg = WorldModelConfig(n_layers=2, d_model=64, d_ff=128, n_heads=4)
    model = WorldModelTransformer(cfg).eval()
    hist_tok = torch.randint(0, cfg.vocab_size, (2, cfg.history_len, cfg.patches_per_frame))
    hist_act = torch.randint(0, cfg.num_actions, (2, cfg.history_len))

    with torch.no_grad():
        fast = model(hist_tok, hist_act, alpha=0.0, capture_trace=False)
        traced = model(hist_tok, hist_act, alpha=0.0, capture_trace=True)

    assert fast.attn_weights is None and fast.next_residuals is None
    assert traced.attn_weights is not None and len(traced.attn_weights) == cfg.n_layers
    assert traced.next_residuals is not None and len(traced.next_residuals) == cfg.n_layers
    assert torch.allclose(fast.logits, traced.logits, atol=1e-4)


def test_mps_batched_inference_under_30ms() -> None:
    device = get_device()
    model = WorldModelTransformer(WorldModelConfig()).to(device).eval()
    ms = benchmark_inference(model, device, runs=20)
    assert ms < 30.0, f"Batched B=2 inference latency too high: {ms:.2f} ms/frame"


@pytest.mark.skipif(
    not Path("checkpoints/base_world_model.pt").exists(),
    reason="Trained base checkpoint not yet unpacked (run Colab notebook first)",
)
def test_trained_base_world_model_accuracy() -> None:
    device = get_device()
    model = load_world_model("checkpoints/base_world_model.pt", device=device)

    probes = np.load("data/probe_suite_tokens.npz")
    h = model.cfg.history_len
    ctx_tok = torch.from_numpy(probes["ctx_tokens"][:, -h:, :, :].astype(np.int64)).to(device)
    ctx_act = torch.from_numpy(probes["ctx_actions"][:, -h:].astype(np.int64)).to(device)
    gt_base = torch.from_numpy(probes["gt_base_tokens"].reshape(-1, 64).astype(np.int64)).to(device)

    with torch.no_grad():
        out = model(ctx_tok, ctx_act, alpha=0.0, capture_trace=False)
        preds = out.logits.argmax(dim=-1)
        acc = float((preds == gt_base).float().mean().item())

    assert acc > 0.94, f"Base model probe accuracy too low: {acc * 100:.2f}%"

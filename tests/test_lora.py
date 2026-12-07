"""Milestone 3 verification: LoRALinear alpha=0 parity, batched dual-alpha, QR-SVD accuracy, and adapter save/load."""

from pathlib import Path

import pytest
import torch

from model.eval_divergence import evaluate_probes
from model.lora import LoRALinear, attach_lora, iter_lora_modules, load_lora_adapter, save_lora_adapter
from model.transformer import WorldModelConfig, WorldModelTransformer


def test_lora_alpha_zero_exact_equivalence_and_batched_dual_alpha() -> None:
    torch.manual_seed(0)
    cfg = WorldModelConfig(n_layers=2, d_model=64, d_ff=128, n_heads=4)
    model = WorldModelTransformer(cfg).eval()
    hist_tok = torch.randint(0, cfg.vocab_size, (1, cfg.history_len, cfg.patches_per_frame))
    hist_act = torch.randint(0, cfg.num_actions, (1, cfg.history_len))

    with torch.no_grad():
        base_logits = model(hist_tok, hist_act, alpha=0.0).logits

    attach_lora(model, r=4, lora_scale=8.0, freeze_base=True)
    # Give lora_B non-zero weights so delta is active
    with torch.no_grad():
        for _, mod in iter_lora_modules(model):
            assert mod.lora_B is not None
            mod.lora_B.normal_(0.0, 0.05)

        zero_logits = model(hist_tok, hist_act, alpha=0.0).logits
        one_logits = model(hist_tok, hist_act, alpha=1.0).logits

        # Batched B=2: sample 0 has alpha=0.0, sample 1 has alpha=1.0
        dual_tok = hist_tok.repeat(2, 1, 1)
        dual_act = hist_act.repeat(2, 1)
        dual_logits = model(dual_tok, dual_act, alpha=torch.tensor([0.0, 1.0])).logits

    assert torch.max(torch.abs(base_logits - zero_logits)).item() < 1e-6
    assert torch.max(torch.abs(one_logits - base_logits)).item() > 1e-3
    assert torch.max(torch.abs(dual_logits[0:1] - zero_logits)).item() < 1e-5
    assert torch.max(torch.abs(dual_logits[1:2] - one_logits)).item() < 1e-5


def test_lora_fast_qr_svd_matches_dense_svd() -> None:
    torch.manual_seed(1)
    layer = LoRALinear(128, 192)
    layer.attach_adapter(r=8, lora_scale=16.0)
    with torch.no_grad():
        assert layer.lora_B is not None
        layer.lora_B.normal_(0.0, 0.1)

    dense_dw = layer.delta_weight(alpha=1.0).detach().float().cpu()
    _, s_dense, _ = torch.linalg.svd(dense_dw, full_matrices=False)
    u, s_fast, vh = layer.fast_svd(alpha=1.0)

    assert torch.allclose(s_fast, s_dense[:8], atol=1e-5)
    reconstructed = (u * s_fast.unsqueeze(0)) @ vh
    assert torch.allclose(reconstructed, dense_dw, atol=1e-5)


def test_lora_adapter_save_and_load_roundtrip(tmp_path: Path) -> None:
    cfg = WorldModelConfig(n_layers=2, d_model=64, d_ff=128, n_heads=4)
    m1 = WorldModelTransformer(cfg).eval()
    attach_lora(m1, r=4, lora_scale=8.0)
    with torch.no_grad():
        for _, mod in iter_lora_modules(m1):
            assert mod.lora_B is not None
            mod.lora_B.normal_(0.0, 0.05)

    out_path = tmp_path / "adapter.pt"
    save_lora_adapter(m1, out_path, metadata={"name": "test_shift"})

    m2 = WorldModelTransformer(cfg).eval()
    m2.load_state_dict({k: v for k, v in m1.state_dict().items() if "lora_" not in k}, strict=False)
    meta = load_lora_adapter(m2, out_path)
    assert meta["name"] == "test_shift"

    hist_tok = torch.randint(0, cfg.vocab_size, (1, cfg.history_len, cfg.patches_per_frame))
    hist_act = torch.randint(0, cfg.num_actions, (1, cfg.history_len))
    with torch.no_grad():
        assert torch.allclose(m1(hist_tok, hist_act, alpha=1.0).logits, m2(hist_tok, hist_act, alpha=1.0).logits, atol=1e-5)


@pytest.mark.skipif(
    not (Path("checkpoints/base_world_model.pt").exists() and Path("checkpoints/adapters/low_gravity.pt").exists()),
    reason="Trained base & LoRA checkpoints not yet unpacked (run Colab notebook first)",
)
def test_trained_low_gravity_divergence() -> None:
    report = evaluate_probes(
        Path("checkpoints/base_world_model.pt"),
        Path("checkpoints/adapters/low_gravity.pt"),
        Path("checkpoints/vqvae.pt"),
        Path("data"),
    )
    a1 = report["alpha_sweep"]["1.0"]
    assert a1["divergent_acc_vs_low"] > 0.90
    assert a1["control_acc_vs_base"] > 0.95
    assert a1["mean_dy_shift_divergent_px"] < -0.5

    y_base = report["jump_rollout_y_trajectory"]["0.0"]
    y_low = report["jump_rollout_y_trajectory"]["1.0"]
    assert min(y_low) < min(y_base) - 4.0

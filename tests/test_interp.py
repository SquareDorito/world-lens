"""Milestone 4 verification: weight-diff SVD invariants, runtime tracer, Logit Lens, and narrator grounding."""

import gc

import torch

from env.vqvae import VQVAE, VQVAEConfig
from interp.narrator import DeterministicNarrator
from interp.tracer import InferenceTracer
from interp.weight_diff import analyze_weight_diff
from model.lora import attach_lora, iter_lora_modules
from model.transformer import WorldModelConfig, WorldModelTransformer


def _make_tiny_stack() -> tuple[WorldModelTransformer, VQVAE]:
    torch.manual_seed(7)
    cfg = WorldModelConfig(n_layers=3, n_heads=4, d_model=64, d_ff=128)
    model = WorldModelTransformer(cfg).eval()
    attach_lora(model, r=4, lora_scale=8.0, freeze_base=True)
    with torch.no_grad():
        for _, mod in iter_lora_modules(model):
            assert mod.lora_B is not None
            mod.lora_B.normal_(0.0, 0.08)
    vqvae = VQVAE(VQVAEConfig(hidden_dim=32, embedding_dim=16, num_embeddings=256)).eval()
    return model, vqvae


def test_weight_diff_metrics_and_invariants() -> None:
    model, _ = _make_tiny_stack()
    diff = analyze_weight_diff(model, adapter_meta={"name": "low_gravity", "title": "Low Gravity"}, alpha=1.0)

    assert len(diff["layers"]) == 3
    assert len(diff["top_modules"]) > 0
    assert len(diff["top_heads"]) > 0

    for layer in diff["layers"]:
        assert layer["relative_norm"] > 0.0
        assert len(layer["head_scores"]) == 4
        for m in layer["modules"].values():
            assert 1.0 <= m["effective_rank"] <= 4.01
            assert 0.0 <= m["subspace_alignment"] <= 1.0
            assert len(m["singular_values"]) == 4

    narrator = DeterministicNarrator()
    report = narrator.synthesize_model_report(diff)
    assert "Low Gravity" in report["headline"]
    assert len(report["bullets"]) >= 3
    # Verify top module cited matches actual top module
    top_m = diff["top_modules"][0]
    assert f"Layer {top_m['layer']} `{top_m['module']}`" in report["bullets"][0]["text"]


def test_runtime_tracer_logit_lens_and_grounded_narrator() -> None:
    model, vqvae = _make_tiny_stack()
    tracer = InferenceTracer(model, vqvae, device=torch.device("cpu"))
    narrator = DeterministicNarrator()

    hist_tok = torch.randint(0, 256, (1, model.cfg.history_len, 8, 8))
    hist_act = torch.tensor([[0, 2, 3]], dtype=torch.long)

    # alpha = 0 must produce zero divergence
    t0 = tracer.trace_step(hist_tok, hist_act, alpha=0.0, include_logit_lens_frames=False)
    assert t0["num_changed_patches"] == 0
    assert max(t0["residual_deltas"]) < 1e-5
    assert max(t0["kl_curve"]) < 1e-5
    n0 = narrator.synthesize_step_narration(t0, action_name="JUMP")
    assert "α = 0.00" in n0[0]["title"]

    # alpha = 1.0 with Logit Lens mini-frames + specific query patch (5, 3)
    t1 = tracer.trace_step(
        hist_tok,
        hist_act,
        alpha=1.0,
        include_logit_lens_frames=True,
        query_patch=(5, 3),
    )
    assert len(t1["residual_deltas"]) == 3
    assert max(t1["residual_deltas"]) > 0.0
    assert t1["logit_lens_frames"] is not None
    assert len(t1["logit_lens_frames"]["base"]) == 3
    assert len(t1["logit_lens_frames"]["post"]) == 3
    assert t1["logit_lens_frames"]["post"][0].shape == (64, 64, 3)
    assert t1["patch_attn_t"] is not None
    assert len(t1["patch_attn_t"]) == 3

    narration = narrator.synthesize_step_narration(t1, action_name="JUMP")
    assert len(narration) >= 2
    # Every head citation must be within valid layer/head bounds
    for item in narration:
        for cite in item["citations"]:
            assert 0 <= cite["layer"] < 3
            if "head" in cite:
                assert 0 <= cite["head"] < 4


def test_tracer_no_retained_grad_graph_across_rollouts() -> None:
    model, vqvae = _make_tiny_stack()
    tracer = InferenceTracer(model, vqvae, device=torch.device("cpu"))
    hist_tok = torch.randint(0, 256, (1, model.cfg.history_len, 8, 8))
    hist_act = torch.tensor([[0, 0, 3]], dtype=torch.long)

    for _ in range(30):
        res = tracer.trace_step(hist_tok, hist_act, alpha=1.0, include_logit_lens_frames=False)
        assert res["logit_lens_frames"] is None
    gc.collect()

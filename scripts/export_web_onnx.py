"""Export world-lens VQ-VAE + WorldModelTransformer + LoRA to browser-ready ONNX graphs and static data."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from env.platformer import GRID_SIZE
from env.vqvae import VQVAE, load_vqvae
from model.lora import load_lora_adapter
from model.transformer import WorldModelTransformer, load_world_model
from server.session import frame_to_data_url


class TracedWorldModelONNX(nn.Module):
    """ONNX wrapper running batched B=2 (Base alpha=0 vs Post alpha=user) + Logit Lens in one pass."""

    def __init__(self, model: WorldModelTransformer) -> None:
        super().__init__()
        self.model = model
        self.q_slice = model.next_query_slice()
        self.ft_slice = model.frame_token_slice(model.cfg.history_len - 1)
        self.ftm1_slice = model.frame_token_slice(model.cfg.history_len - 2)

    def forward(
        self,
        hist_tokens: torch.Tensor,  # int64 (2, 3, 64)
        hist_actions: torch.Tensor,  # int64 (2, 3)
        alpha: torch.Tensor,  # float32 (2,) -> [0.0, user_alpha]
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        out = self.model(hist_tokens, hist_actions, alpha=alpha, capture_trace=True)
        assert out.attn_weights is not None and out.next_residuals is not None

        final_preds = out.logits.argmax(dim=-1)  # (2, 64)
        base_tokens = final_preds[0].view(GRID_SIZE, GRID_SIZE)
        post_tokens = final_preds[1].view(GRID_SIZE, GRID_SIZE)

        res_deltas = []
        kl_means = []
        kl_maxs = []
        lens_base = []
        lens_post = []

        for h_l in out.next_residuals:
            dh = (h_l[1] - h_l[0]).float()
            dh_norm = torch.sqrt((dh * dh).sum(dim=-1) + 1e-12).mean()
            res_deltas.append(dh_norm)

            ll_logits = self.model.unembed(h_l).float()  # (2, 64, V)
            log_p_base = F.log_softmax(ll_logits[0], dim=-1)
            log_p_post = F.log_softmax(ll_logits[1], dim=-1)
            p_post = torch.exp(log_p_post)
            kl_patch = torch.clamp((p_post * (log_p_post - log_p_base)).sum(dim=-1), min=0.0)
            kl_means.append(kl_patch.mean())
            kl_maxs.append(kl_patch.max())

            ll_preds = ll_logits.argmax(dim=-1)
            lens_base.append(ll_preds[0].view(GRID_SIZE, GRID_SIZE))
            lens_post.append(ll_preds[1].view(GRID_SIZE, GRID_SIZE))

        attn_t_layers = [a[:, :, self.q_slice, self.ft_slice] for a in out.attn_weights]
        attn_tm1_layers = [a[:, :, self.q_slice, self.ftm1_slice] for a in out.attn_weights]

        # Stack to (2, n_layers, n_heads, 64, 64)
        attn_q_to_t = torch.stack(attn_t_layers, dim=1)
        attn_q_to_tm1 = torch.stack(attn_tm1_layers, dim=1)

        return (
            base_tokens,
            post_tokens,
            torch.stack(res_deltas, dim=0),
            torch.stack(kl_means, dim=0),
            torch.stack(kl_maxs, dim=0),
            torch.stack(lens_base, dim=0),
            torch.stack(lens_post, dim=0),
            attn_q_to_t,
            attn_q_to_tm1,
        )


class VQVAEEncodeONNX(nn.Module):
    def __init__(self, vqvae: VQVAE) -> None:
        super().__init__()
        self.vqvae = vqvae

    def forward(self, frame_rgb_u8: torch.Tensor) -> torch.Tensor:
        # frame_rgb_u8: uint8 (1, 64, 64, 3) -> int64 (1, 8, 8)
        x = frame_rgb_u8.float().permute(0, 3, 1, 2) / 255.0
        z_e = self.vqvae.encoder(x)
        # Explicit nearest-code lookup (clean ONNX ops)
        b, d, h, w = z_e.shape
        flat_x = z_e.permute(0, 2, 3, 1).reshape(-1, d)
        emb = self.vqvae.quantizer.embedding
        dists = (
            (flat_x * flat_x).sum(dim=1, keepdim=True)
            + (emb * emb).sum(dim=1).unsqueeze(0)
            - 2.0 * torch.matmul(flat_x, emb.t())
        )
        return dists.argmin(dim=1).view(b, h, w)


class VQVAEDecodeONNX(nn.Module):
    def __init__(self, vqvae: VQVAE) -> None:
        super().__init__()
        self.vqvae = vqvae

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: int64 (B, 8, 8) -> uint8 (B, 64, 64, 3)
        z_q = self.vqvae.quantizer.decode_indices(tokens)
        rgb = self.vqvae.decoder(z_q)
        return rgb.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).permute(0, 2, 3, 1)


def _export_single_file(
    module: nn.Module,
    args: tuple,
    out_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict | None = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Use legacy TorchScript exporter (opset 17) for compact single-file browser-compatible ONNX
    torch.onnx.export(
        module,
        args,
        str(out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[onnx] Exported {out_path} ({mb:.2f} MB)")


def export_static_data(data_dir: Path, artifacts_dir: Path, out_data_dir: Path, history_len: int) -> None:
    out_data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy offline weight diff + patch notes JSON
    diff_src = artifacts_dir / "low_gravity_weight_diff.json"
    (out_data_dir / "weight_diff.json").write_text(diff_src.read_text())

    # 2. Bundle all 24 probes with pre-tokenized history + semantic masks + thumbnails
    meta = json.loads((data_dir / "probe_metadata.json").read_text())
    raw_frames = np.load(data_dir / "probe_suite.npz")
    raw_tokens = np.load(data_dir / "probe_suite_tokens.npz")

    probes_bundle = []
    for m in meta:
        idx = int(m["index"])
        masks_t = {
            k.removeprefix("mask_t_"): raw_frames[k][idx].astype(int).tolist()
            for k in raw_frames.files
            if k.startswith("mask_t_")
        }
        masks_tm1 = {
            k.removeprefix("mask_tm1_"): raw_frames[k][idx].astype(int).tolist()
            for k in raw_frames.files
            if k.startswith("mask_tm1_")
        }
        probes_bundle.append(
            {
                "index": idx,
                "id": m["id"],
                "category": m["category"],
                "title": m["title"],
                "description": m["description"],
                "gt_dy_shift": m["gt_dy_shift"],
                "cur_state": m["cur_state"],
                "ctx_tokens": raw_tokens["ctx_tokens"][idx, -history_len:].astype(int).tolist(),
                "ctx_actions": raw_tokens["ctx_actions"][idx, -history_len:].astype(int).tolist(),
                "masks_t": masks_t,
                "masks_tm1": masks_tm1,
                "thumbnail": frame_to_data_url(raw_frames["ctx_frames"][idx, -1]),
            }
        )

    out_probes = out_data_dir / "probes.json"
    out_probes.write_text(json.dumps(probes_bundle))
    print(f"[onnx] Exported {out_probes} ({out_probes.stat().st_size / 1024:.1f} KB, {len(probes_bundle)} probes)")


def verify_parity(
    wm_wrapper: TracedWorldModelONNX,
    enc_wrapper: VQVAEEncodeONNX,
    dec_wrapper: VQVAEDecodeONNX,
    models_dir: Path,
    data_dir: Path,
) -> None:
    probes_tok = np.load(data_dir / "probe_suite_tokens.npz")
    probes_fr = np.load(data_dir / "probe_suite.npz")

    # Test on jump_center probe (index 0)
    h = wm_wrapper.model.cfg.history_len
    ht = probes_tok["ctx_tokens"][0, -h:].reshape(1, h, 64).astype(np.int64)
    ha = probes_tok["ctx_actions"][0, -h:].reshape(1, h).astype(np.int64)
    ht_b2 = np.repeat(ht, 2, axis=0)
    ha_b2 = np.repeat(ha, 2, axis=0)
    alpha_b2 = np.array([0.0, 1.0], dtype=np.float32)

    with torch.no_grad():
        pt_out = wm_wrapper(
            torch.from_numpy(ht_b2),
            torch.from_numpy(ha_b2),
            torch.from_numpy(alpha_b2),
        )

    sess_wm = ort.InferenceSession(str(models_dir / "world_model_traced.onnx"), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    for _ in range(5):
        ort_out = sess_wm.run(None, {"hist_tokens": ht_b2, "hist_actions": ha_b2, "alpha": alpha_b2})
    ms_wm = (time.perf_counter() - t0) * 1000.0 / 5.0

    assert np.array_equal(pt_out[0].numpy(), ort_out[0]), "base_tokens mismatch"
    assert np.array_equal(pt_out[1].numpy(), ort_out[1]), "post_tokens mismatch"
    assert np.allclose(pt_out[2].numpy(), ort_out[2], atol=1e-4), "residual_deltas mismatch"
    assert np.allclose(pt_out[3].numpy(), ort_out[3], atol=1e-4), "kl_curve mismatch"
    assert np.allclose(pt_out[4].numpy(), ort_out[4], atol=1e-4), "kl_max_curve mismatch"
    assert np.array_equal(pt_out[5].numpy(), ort_out[5]), "lens_base_tokens mismatch"
    assert np.array_equal(pt_out[6].numpy(), ort_out[6]), "lens_post_tokens mismatch"
    assert np.allclose(pt_out[7].numpy(), ort_out[7], atol=1e-4), "attn_q_to_t mismatch"
    assert np.allclose(pt_out[8].numpy(), ort_out[8], atol=1e-4), "attn_q_to_tm1 mismatch"

    # Verify VQ-VAE encode & decode
    frame0 = probes_fr["ctx_frames"][0, -1:][0:1]  # (1, 64, 64, 3) uint8
    with torch.no_grad():
        pt_enc = enc_wrapper(torch.from_numpy(frame0)).numpy()
        pt_dec = dec_wrapper(torch.from_numpy(np.stack([ort_out[0], ort_out[1]], axis=0))).numpy()

    sess_enc = ort.InferenceSession(str(models_dir / "vqvae_encode.onnx"), providers=["CPUExecutionProvider"])
    sess_dec = ort.InferenceSession(str(models_dir / "vqvae_decode.onnx"), providers=["CPUExecutionProvider"])
    ort_enc = sess_enc.run(None, {"frame_rgb": frame0})[0]
    t1 = time.perf_counter()
    ort_dec = sess_dec.run(None, {"tokens": np.stack([ort_out[0], ort_out[1]], axis=0)})[0]
    ms_dec = (time.perf_counter() - t1) * 1000.0

    assert np.array_equal(pt_enc, ort_enc), "vqvae_encode mismatch"
    assert np.max(np.abs(pt_dec.astype(int) - ort_dec.astype(int))) <= 1, "vqvae_decode mismatch"
    print(
        f"[onnx] Parity 100% VERIFIED! CPU ORT latency: "
        f"world_model={ms_wm:.1f} ms | vqvae_decode(B=2)={ms_dec:.1f} ms | "
        f"jump_center changed_patches={int((ort_out[0] != ort_out[1]).sum())}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export world-lens checkpoints to ONNX for browser deployment.")
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--web-public", type=Path, default=Path("web/public"))
    args = parser.parse_args()

    cpu = torch.device("cpu")
    vqvae = load_vqvae(str(args.checkpoints_dir / "vqvae.pt"), device=cpu).eval()
    model = load_world_model(str(args.checkpoints_dir / "base_world_model.pt"), device=cpu).eval()
    load_lora_adapter(model, str(args.checkpoints_dir / "adapters/low_gravity.pt"), device=cpu)

    wm_wrapper = TracedWorldModelONNX(model).eval()
    enc_wrapper = VQVAEEncodeONNX(vqvae).eval()
    dec_wrapper = VQVAEDecodeONNX(vqvae).eval()

    models_dir = args.web_public / "models"
    h = model.cfg.history_len

    _export_single_file(
        wm_wrapper,
        (
            torch.zeros((2, h, 64), dtype=torch.long),
            torch.zeros((2, h), dtype=torch.long),
            torch.tensor([0.0, 1.0], dtype=torch.float32),
        ),
        models_dir / "world_model_traced.onnx",
        input_names=["hist_tokens", "hist_actions", "alpha"],
        output_names=[
            "base_tokens",
            "post_tokens",
            "residual_deltas",
            "kl_curve",
            "kl_max_curve",
            "lens_base_tokens",
            "lens_post_tokens",
            "attn_q_to_t",
            "attn_q_to_tm1",
        ],
    )

    _export_single_file(
        enc_wrapper,
        (torch.zeros((1, 64, 64, 3), dtype=torch.uint8),),
        models_dir / "vqvae_encode.onnx",
        input_names=["frame_rgb"],
        output_names=["tokens"],
    )

    _export_single_file(
        dec_wrapper,
        (torch.zeros((2, 8, 8), dtype=torch.long),),
        models_dir / "vqvae_decode.onnx",
        input_names=["tokens"],
        output_names=["frames_rgb"],
        dynamic_axes={"tokens": {0: "batch"}, "frames_rgb": {0: "batch"}},
    )

    export_static_data(args.data_dir, args.artifacts_dir, args.web_public / "data", history_len=h)
    verify_parity(wm_wrapper, enc_wrapper, dec_wrapper, models_dir, args.data_dir)


if __name__ == "__main__":
    main()

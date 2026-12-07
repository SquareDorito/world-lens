"""Runtime activation, spatial attention, and Logit Lens tracer for world-lens.

Runs a single batched B=2 forward pass (alpha=[0.0, user_alpha]) to capture:
  - Base vs. Post-Trained next-frame predictions & pixel centroid shift
  - Per-layer residual stream divergence ||h_l^post - h_l^base||_2
  - Per-layer Logit Lens KL divergence, commit layer, and on-demand decoded mini-frames
  - Per-(layer, head) 8x8 spatial attention maps onto frame_t and frame_{t-1}
  - Grounded semantic region attention mass shifts
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from env.platformer import GRID_SIZE, PATCH_SIZE, PLATFORMS, estimate_player_centroid
from env.vqvae import VQVAE, tensor_to_frames
from model.transformer import WorldModelTransformer

REGION_LABELS: Dict[str, str] = {
    "player_t": "player (frame t)",
    "player_tm1": "player (frame t-1 / velocity cue)",
    "floor_below_player": "floor below player",
    "air_above_player": "air above player",
    "platforms": "platforms",
    "walls": "walls",
}


def auto_semantic_masks_from_frame(frame_rgb: np.ndarray) -> Dict[str, np.ndarray]:
    """Derive 8x8 semantic region masks directly from any decoded 64x64 frame (for Imagination mode)."""
    cx, cy = estimate_player_centroid(frame_rgb)
    pr = min(GRID_SIZE - 1, max(0, int(cy) // PATCH_SIZE))
    pc = min(GRID_SIZE - 1, max(0, int(cx) // PATCH_SIZE))

    player = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    player[pr, pc] = 1.0
    # Include neighboring cell if centroid is near a patch boundary
    if int(cy) % PATCH_SIZE <= 2 and pr > 0:
        player[pr - 1, pc] = 1.0
    elif int(cy) % PATCH_SIZE >= 5 and pr < GRID_SIZE - 1:
        player[pr + 1, pc] = 1.0

    floor_below = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    c0, c1 = max(0, pc - 1), min(GRID_SIZE, pc + 2)
    if pr + 1 < GRID_SIZE:
        floor_below[pr + 1 :, c0:c1] = 1.0

    air_above = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    if pr > 0:
        air_above[max(0, pr - 2) : pr, c0:c1] = 1.0

    platforms = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    for x0, x1, y0, y1 in PLATFORMS:
        r0, r1 = y0 // PATCH_SIZE, min(GRID_SIZE, (y1 + PATCH_SIZE - 1) // PATCH_SIZE)
        p0, p1 = x0 // PATCH_SIZE, min(GRID_SIZE, (x1 + PATCH_SIZE - 1) // PATCH_SIZE)
        platforms[r0:r1, p0:p1] = 1.0

    walls = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    walls[0, :] = 1.0
    walls[:, 0] = 1.0
    walls[:, GRID_SIZE - 1] = 1.0

    floor = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    floor[GRID_SIZE - 1, :] = 1.0

    return {
        "player": player,
        "floor_below_player": floor_below,
        "air_above_player": air_above,
        "platforms": platforms,
        "walls": walls,
        "floor": floor,
    }


def _compute_region_shifts(
    attn_t_base: np.ndarray,  # (L, H, 8, 8)
    attn_t_post: np.ndarray,  # (L, H, 8, 8)
    attn_tm1_base: np.ndarray,  # (L, H, 8, 8)
    attn_tm1_post: np.ndarray,  # (L, H, 8, 8)
    masks_t: Dict[str, np.ndarray],
    masks_tm1: Dict[str, np.ndarray],
) -> List[List[Dict[str, float]]]:
    """Compute per-(layer, head) attention mass shifts onto named semantic regions (in percentage points)."""
    n_layers, n_heads = attn_t_base.shape[:2]
    out: List[List[Dict[str, float]]] = []

    for l in range(n_layers):
        row: List[Dict[str, float]] = []
        for h in range(n_heads):
            # Normalize combined mass over frame_t + frame_{t-1} so percentages are intuitive
            tot_b = float(attn_t_base[l, h].sum() + attn_tm1_base[l, h].sum()) + 1e-8
            tot_p = float(attn_t_post[l, h].sum() + attn_tm1_post[l, h].sum()) + 1e-8

            bt = attn_t_base[l, h] / tot_b
            pt = attn_t_post[l, h] / tot_p
            btm1 = attn_tm1_base[l, h] / tot_b
            ptm1 = attn_tm1_post[l, h] / tot_p

            shifts = {
                "player_t": round(float(((pt - bt) * masks_t["player"]).sum()) * 100.0, 2),
                "player_tm1": round(float(((ptm1 - btm1) * masks_tm1["player"]).sum()) * 100.0, 2),
                "floor_below_player": round(
                    float(((pt - bt) * masks_t["floor_below_player"]).sum()) * 100.0, 2
                ),
                "air_above_player": round(
                    float(((pt - bt) * masks_t["air_above_player"]).sum()) * 100.0, 2
                ),
                "platforms": round(float(((pt - bt) * masks_t["platforms"]).sum()) * 100.0, 2),
                "walls": round(float(((pt - bt) * masks_t["walls"]).sum()) * 100.0, 2),
            }
            row.append(shifts)
        out.append(row)
    return out


class InferenceTracer:
    """Runs batched Base vs. Post-Trained world model passes and extracts compact mech-interp traces."""

    def __init__(
        self,
        model: WorldModelTransformer,
        vqvae: VQVAE,
        device: torch.device,
    ) -> None:
        self.model = model
        self.vqvae = vqvae
        self.device = device
        self.model.eval()
        self.vqvae.eval()

    @torch.no_grad()
    def trace_step(
        self,
        hist_tokens: torch.Tensor,  # (H, 8, 8) or (1, H, 8, 8)
        hist_actions: torch.Tensor,  # (H,) or (1, H)
        alpha: float = 1.0,
        masks_t: Optional[Dict[str, np.ndarray]] = None,
        masks_tm1: Optional[Dict[str, np.ndarray]] = None,
        include_logit_lens_frames: bool = False,
        query_patch: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        cfg = self.model.cfg

        if hist_tokens.ndim == 3:
            hist_tokens = hist_tokens.unsqueeze(0)
        if hist_actions.ndim == 1:
            hist_actions = hist_actions.unsqueeze(0)

        # Slice to model history_len if caller passes longer buffer
        tok_in = hist_tokens[:, -cfg.history_len :].to(self.device, dtype=torch.long)
        act_in = hist_actions[:, -cfg.history_len :].to(self.device, dtype=torch.long)

        # Single batched B=2 pass: sample 0 = Base (alpha=0), sample 1 = Post-Trained (alpha=user)
        dual_tok = tok_in.repeat(2, 1, 1, 1)
        dual_act = act_in.repeat(2, 1)
        alpha_vec = torch.tensor([0.0, float(alpha)], device=self.device)

        out = self.model(dual_tok, dual_act, alpha=alpha_vec, capture_trace=True)
        assert out.attn_weights is not None and out.next_residuals is not None

        preds = out.logits.argmax(dim=-1)  # (2, 64)
        base_tok_8x8 = preds[0].view(GRID_SIZE, GRID_SIZE)
        post_tok_8x8 = preds[1].view(GRID_SIZE, GRID_SIZE)
        changed_mask = (post_tok_8x8 != base_tok_8x8).cpu().numpy()  # (8, 8) bool
        num_changed = int(changed_mask.sum())

        # Decode both predicted frames in a single B=2 VQ-VAE call
        decoded = tensor_to_frames(self.vqvae.decode_tokens(preds.view(2, GRID_SIZE, GRID_SIZE)))
        base_frame = decoded[0]
        post_frame = decoded[1]

        bx, by = estimate_player_centroid(base_frame)
        px, py = estimate_player_centroid(post_frame)
        dx_shift = round(float(px - bx), 2)
        dy_shift = round(float(py - by), 2)

        # Derive semantic masks automatically from frame_t and frame_{t-1} if not provided by simulator
        if masks_t is None or masks_tm1 is None:
            ctx_pair = torch.stack([tok_in[0, -2], tok_in[0, -1]], dim=0)
            ctx_frames = tensor_to_frames(self.vqvae.decode_tokens(ctx_pair))
            masks_tm1 = masks_tm1 or auto_semantic_masks_from_frame(ctx_frames[0])
            masks_t = masks_t or auto_semantic_masks_from_frame(ctx_frames[1])

        # --- Per-layer Residual Deltas & Logit Lens ---
        residual_deltas: List[float] = []
        residual_spatial_8x8: List[List[List[float]]] = []
        kl_curve: List[float] = []
        kl_max_curve: List[float] = []
        lens_changed_counts: List[int] = []
        lens_base_tokens_all: List[torch.Tensor] = []
        lens_post_tokens_all: List[torch.Tensor] = []
        commit_layer: Optional[int] = None

        final_changed_flat = (preds[1] != preds[0])
        for l_idx, h_l in enumerate(out.next_residuals):
            # h_l: (2, 64, d_model)
            dh = (h_l[1] - h_l[0]).float()  # (64, d)
            dh_norms = torch.linalg.norm(dh, dim=-1)  # (64,)
            residual_deltas.append(round(float(dh_norms.mean().item()), 4))
            residual_spatial_8x8.append(
                np.round(dh_norms.view(GRID_SIZE, GRID_SIZE).cpu().numpy(), 3).tolist()
            )

            # Logit Lens projection
            ll_logits = self.model.unembed(h_l).float()  # (2, 64, V)
            log_p_base = F.log_softmax(ll_logits[0], dim=-1)
            log_p_post = F.log_softmax(ll_logits[1], dim=-1)
            p_post = log_p_post.exp()
            kl_per_patch = (p_post * (log_p_post - log_p_base)).sum(dim=-1).clamp_min(0.0)  # (64,)
            kl_curve.append(round(float(kl_per_patch.mean().item()), 5))
            kl_max_curve.append(round(float(kl_per_patch.max().item()), 4))

            ll_preds = ll_logits.argmax(dim=-1)  # (2, 64)
            ll_changed = ll_preds[1] != ll_preds[0]
            lens_changed_counts.append(int(ll_changed.sum().item()))
            lens_base_tokens_all.append(ll_preds[0].view(GRID_SIZE, GRID_SIZE))
            lens_post_tokens_all.append(ll_preds[1].view(GRID_SIZE, GRID_SIZE))

            if commit_layer is None and num_changed > 0:
                # Commit when layer already predicts >=50% of final diverged patches differently from base
                overlap = int((ll_changed & final_changed_flat).sum().item())
                if overlap >= max(1, (num_changed + 1) // 2):
                    commit_layer = l_idx

        # --- Per-(layer, head) Spatial Attention Maps ---
        q_slice = self.model.next_query_slice()
        ft_slice = self.model.frame_token_slice(cfg.history_len - 1)  # frame t
        ftm1_slice = self.model.frame_token_slice(cfg.history_len - 2)  # frame t-1
        at_idx = self.model.action_token_index(cfg.history_len - 1)  # action t

        # Focus query aggregation on diverged patches (or player patches if 0 diverged)
        if num_changed > 0:
            q_weights = torch.from_numpy(changed_mask.reshape(64).astype(np.float32)).to(self.device)
        else:
            q_weights = torch.from_numpy(masks_t["player"].reshape(64).astype(np.float32)).to(self.device)
        q_weights = q_weights / (q_weights.sum() + 1e-8)  # (64,)

        n_l, n_h = cfg.n_layers, cfg.n_heads
        attn_t_base = np.zeros((n_l, n_h, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        attn_t_post = np.zeros((n_l, n_h, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        attn_tm1_base = np.zeros((n_l, n_h, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        attn_tm1_post = np.zeros((n_l, n_h, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        act_to_t_delta = np.zeros((n_l, n_h, GRID_SIZE, GRID_SIZE), dtype=np.float32)

        patch_attn_t: Optional[np.ndarray] = None
        patch_attn_tm1: Optional[np.ndarray] = None
        if query_patch is not None:
            pr_q, pc_q = query_patch
            q_flat_idx = pr_q * GRID_SIZE + pc_q
            patch_attn_t = np.zeros((n_l, n_h, GRID_SIZE, GRID_SIZE), dtype=np.float32)
            patch_attn_tm1 = np.zeros((n_l, n_h, GRID_SIZE, GRID_SIZE), dtype=np.float32)

        for l_idx, a_l in enumerate(out.attn_weights):
            # a_l: (2, H, L, L)
            q_to_t = a_l[:, :, q_slice, ft_slice]  # (2, H, 64, 64)
            q_to_tm1 = a_l[:, :, q_slice, ftm1_slice]  # (2, H, 64, 64)

            agg_t = torch.einsum("q,bhqk->bhk", q_weights, q_to_t).view(2, n_h, GRID_SIZE, GRID_SIZE)
            agg_tm1 = torch.einsum("q,bhqk->bhk", q_weights, q_to_tm1).view(2, n_h, GRID_SIZE, GRID_SIZE)

            attn_t_base[l_idx] = agg_t[0].cpu().numpy()
            attn_t_post[l_idx] = agg_t[1].cpu().numpy()
            attn_tm1_base[l_idx] = agg_tm1[0].cpu().numpy()
            attn_tm1_post[l_idx] = agg_tm1[1].cpu().numpy()

            act_t = a_l[:, :, at_idx, ft_slice].view(2, n_h, GRID_SIZE, GRID_SIZE)
            act_to_t_delta[l_idx] = (act_t[1] - act_t[0]).cpu().numpy()

            if query_patch is not None and patch_attn_t is not None and patch_attn_tm1 is not None:
                patch_attn_t[l_idx] = q_to_t[1, :, q_flat_idx, :].view(n_h, GRID_SIZE, GRID_SIZE).cpu().numpy()
                patch_attn_tm1[l_idx] = q_to_tm1[1, :, q_flat_idx, :].view(n_h, GRID_SIZE, GRID_SIZE).cpu().numpy()

        attn_t_delta = attn_t_post - attn_t_base
        attn_tm1_delta = attn_tm1_post - attn_tm1_base

        # Scalar attention shift score per (layer, head)
        head_shift_scores = np.abs(attn_t_delta).sum(axis=(2, 3)) + np.abs(attn_tm1_delta).sum(axis=(2, 3))
        region_shifts = _compute_region_shifts(
            attn_t_base, attn_t_post, attn_tm1_base, attn_tm1_post, masks_t, masks_tm1
        )

        # On-demand Logit Lens decoded mini-frames (6 Base + 6 Post = 12 tiny frames in 1 batched decode!)
        logit_lens_frames: Optional[Dict[str, List[np.ndarray]]] = None
        if include_logit_lens_frames:
            stacked = torch.stack(lens_base_tokens_all + lens_post_tokens_all, dim=0)  # (2L, 8, 8)
            dec_all = tensor_to_frames(self.vqvae.decode_tokens(stacked))
            logit_lens_frames = {
                "base": [dec_all[i] for i in range(n_l)],
                "post": [dec_all[n_l + i] for i in range(n_l)],
            }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "alpha": round(float(alpha), 3),
            "latency_ms": elapsed_ms,
            "base_tokens": base_tok_8x8.cpu().numpy(),
            "post_tokens": post_tok_8x8.cpu().numpy(),
            "base_frame": base_frame,
            "post_frame": post_frame,
            "changed_mask_8x8": changed_mask.astype(int).tolist(),
            "num_changed_patches": num_changed,
            "base_centroid": [round(bx, 2), round(by, 2)],
            "post_centroid": [round(px, 2), round(py, 2)],
            "dx_shift_px": dx_shift,
            "dy_shift_px": dy_shift,
            "residual_deltas": residual_deltas,
            "residual_spatial_8x8": residual_spatial_8x8,
            "kl_curve": kl_curve,
            "kl_max_curve": kl_max_curve,
            "lens_changed_counts": lens_changed_counts,
            "commit_layer": commit_layer,
            "attn_t_base": np.round(attn_t_base, 4).tolist(),
            "attn_t_post": np.round(attn_t_post, 4).tolist(),
            "attn_t_delta": np.round(attn_t_delta, 4).tolist(),
            "attn_tm1_base": np.round(attn_tm1_base, 4).tolist(),
            "attn_tm1_post": np.round(attn_tm1_post, 4).tolist(),
            "attn_tm1_delta": np.round(attn_tm1_delta, 4).tolist(),
            "act_to_t_delta": np.round(act_to_t_delta, 4).tolist(),
            "head_shift_scores": np.round(head_shift_scores, 4).tolist(),
            "region_shifts": region_shifts,
            "logit_lens_frames": logit_lens_frames,
            "patch_attn_t": np.round(patch_attn_t, 4).tolist() if patch_attn_t is not None else None,
            "patch_attn_tm1": np.round(patch_attn_tm1, 4).tolist() if patch_attn_tm1 is not None else None,
        }

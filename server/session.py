"""Model runtime and stateful interactive play session with bounded ring-buffer history."""

from __future__ import annotations

import base64
import io
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from env.platformer import (
    ACTION_NAMES,
    LOW_GRAVITY_PHYSICS,
    NUM_ACTIONS,
    STANDARD_PHYSICS,
    PlatformerEnv,
    PlatformerState,
)
from env.vqvae import VQVAE, VQVAEConfig, frames_to_tensor, get_device, load_vqvae
from interp.narrator import DeterministicNarrator
from interp.tracer import InferenceTracer
from interp.weight_diff import analyze_weight_diff
from model.lora import attach_lora, load_lora_adapter
from model.transformer import WorldModelConfig, WorldModelTransformer, load_world_model


def frame_to_data_url(frame_rgb: np.ndarray) -> str:
    """Encode 64x64 uint8 RGB numpy array as a compact PNG data URL."""
    img = Image.fromarray(frame_rgb.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class ModelRuntime:
    """Holds the VQ-VAE, World Model, active LoRA adapter, tracer, narrator, and probe suite."""

    def __init__(
        self,
        checkpoints_dir: Path = Path("checkpoints"),
        artifacts_dir: Path = Path("artifacts"),
        data_dir: Path = Path("data"),
        device: Optional[torch.device] = None,
    ) -> None:
        self.checkpoints_dir = checkpoints_dir
        self.artifacts_dir = artifacts_dir
        self.data_dir = data_dir
        self.device = device or get_device()
        self.narrator = DeterministicNarrator()

        self.vqvae: VQVAE
        self.model: WorldModelTransformer
        self.tracer: InferenceTracer
        self.active_adapter: str = "low_gravity"
        self.adapter_meta: Dict[str, object] = {}
        self.checkpoints_ready: bool = False
        self.weight_diff_cache: Dict[str, Dict[str, object]] = {}
        self.probes_meta: List[Dict[str, object]] = []
        self.probes_arrays: Optional[Dict[str, np.ndarray]] = None

        self.reload()

    def list_adapters(self) -> List[Dict[str, object]]:
        adapters_dir = self.checkpoints_dir / "adapters"
        out: List[Dict[str, object]] = []
        if adapters_dir.exists():
            for p in sorted(adapters_dir.glob("*.pt")):
                ckpt = torch.load(p, map_location="cpu", weights_only=False)
                meta = ckpt.get("metadata", {})
                out.append(
                    {
                        "name": meta.get("name", p.stem),
                        "title": meta.get("title", p.stem),
                        "description": meta.get("description", ""),
                        "rank": meta.get("rank", 8),
                        "path": str(p),
                    }
                )
        if not out:
            out.append(
                {
                    "name": "low_gravity",
                    "title": "Low Gravity (g: 2 -> 1)",
                    "description": "Awaiting trained adapter checkpoint (run Colab notebook).",
                    "rank": 8,
                    "path": None,
                }
            )
        return out

    def reload(self, adapter_name: Optional[str] = None) -> None:
        self.weight_diff_cache.clear()
        vq_path = self.checkpoints_dir / "vqvae.pt"
        base_path = self.checkpoints_dir / "base_world_model.pt"
        target_adapter = adapter_name or self.active_adapter
        adapter_path = self.checkpoints_dir / "adapters" / f"{target_adapter}.pt"

        if vq_path.exists():
            self.vqvae = load_vqvae(str(vq_path), device=self.device)
        else:
            self.vqvae = VQVAE(VQVAEConfig()).to(self.device).eval()

        if base_path.exists() and adapter_path.exists():
            self.model = load_world_model(str(base_path), device=self.device)
            self.adapter_meta = load_lora_adapter(self.model, str(adapter_path), device=self.device)
            self.active_adapter = target_adapter
            self.checkpoints_ready = True
        else:
            # Graceful fallback so UI/tests run even before checkpoints are unpacked
            if base_path.exists():
                self.model = load_world_model(str(base_path), device=self.device)
            else:
                self.model = WorldModelTransformer(WorldModelConfig()).to(self.device).eval()
            attach_lora(self.model, r=8, lora_scale=16.0, freeze_base=True)
            self.adapter_meta = {
                "name": target_adapter,
                "title": "Low Gravity (untrained placeholder)",
                "description": "Unpack world_lens_bundle.zip from Colab to load trained weights.",
                "rank": 8,
            }
            self.active_adapter = target_adapter
            self.checkpoints_ready = False

        self.tracer = InferenceTracer(self.model, self.vqvae, self.device)
        self._load_probes()

    def _load_probes(self) -> None:
        meta_path = self.data_dir / "probe_metadata.json"
        npz_path = self.data_dir / "probe_suite.npz"
        if meta_path.exists() and npz_path.exists():
            self.probes_meta = json.loads(meta_path.read_text())
            raw = np.load(npz_path)
            self.probes_arrays = {k: raw[k] for k in raw.files}
        else:
            self.probes_meta = []
            self.probes_arrays = None

    def get_probes_catalog(self) -> List[Dict[str, object]]:
        if not self.probes_meta or self.probes_arrays is None:
            return []
        out: List[Dict[str, object]] = []
        for m in self.probes_meta:
            idx = int(m["index"])
            thumb = frame_to_data_url(self.probes_arrays["ctx_frames"][idx, -1])
            out.append(
                {
                    "index": idx,
                    "id": m["id"],
                    "category": m["category"],
                    "title": m["title"],
                    "description": m["description"],
                    "gt_dy_shift": m["gt_dy_shift"],
                    "thumbnail": thumb,
                }
            )
        return out

    def get_weight_diff(self, adapter_name: Optional[str] = None) -> Dict[str, object]:
        name = adapter_name or self.active_adapter
        if name in self.weight_diff_cache:
            return self.weight_diff_cache[name]

        precomputed = self.artifacts_dir / f"{name}_weight_diff.json"
        if precomputed.exists() and self.checkpoints_ready:
            data = json.loads(precomputed.read_text())
            self.weight_diff_cache[name] = data
            return data

        diff = analyze_weight_diff(self.model, adapter_meta=self.adapter_meta, alpha=1.0)
        div_path = self.artifacts_dir / f"{name}_divergence.json"
        div_data = json.loads(div_path.read_text()) if div_path.exists() else None
        diff["patch_notes"] = self.narrator.synthesize_model_report(diff, probe_divergence=div_data)
        self.weight_diff_cache[name] = diff
        return diff


@dataclass
class HistoryEntry:
    step_index: int
    action: int
    mode: str
    probe_id: Optional[str]
    hist_tokens: np.ndarray  # (H, 8, 8) int64
    hist_actions: np.ndarray  # (H,) int64
    masks_t: Optional[Dict[str, np.ndarray]]
    masks_tm1: Optional[Dict[str, np.ndarray]]
    gt_base_frame: Optional[np.ndarray]
    gt_post_frame: Optional[np.ndarray]
    payload: Dict[str, object]


class PlaySession:
    """Stateful per-WebSocket play & inspection session."""

    MAX_HISTORY = 128

    def __init__(self, runtime: ModelRuntime) -> None:
        self.rt = runtime
        self.mode: str = "anchored"  # "anchored" | "imagination"
        self.alpha: float = 1.0
        self.active_probe_id: Optional[str] = None
        self.env = PlatformerEnv(physics=STANDARD_PHYSICS, seed=0)

        h = self.rt.model.cfg.history_len
        self.ctx_tokens: np.ndarray = np.zeros((h, 8, 8), dtype=np.int64)
        self.ctx_actions: np.ndarray = np.zeros((h,), dtype=np.int64)
        self.prev_masks: Optional[Dict[str, np.ndarray]] = None
        self.cur_masks: Optional[Dict[str, np.ndarray]] = None
        self.history: Deque[HistoryEntry] = deque(maxlen=self.MAX_HISTORY)
        self.step_counter: int = 0

        # Initialize cleanly onto the first jump probe if available, else default reset
        if self.rt.probes_meta:
            self.load_probe(self.rt.probes_meta[0]["id"])
        else:
            self.reset()

    @torch.no_grad()
    def _encode_frame(self, frame_rgb: np.ndarray) -> np.ndarray:
        t = frames_to_tensor(frame_rgb, self.rt.device)
        return self.rt.vqvae.encode(t)[0].cpu().numpy().astype(np.int64)

    def _build_step_payload(
        self,
        step_index: int,
        action: int,
        trace: Dict[str, object],
        gt_base_frame: Optional[np.ndarray] = None,
        gt_post_frame: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        act_name = ACTION_NAMES[action]
        narration = self.rt.narrator.synthesize_step_narration(trace, action_name=act_name)

        return {
            "type": "step",
            "step_index": step_index,
            "history_length": len(self.history) + 1,
            "mode": self.mode,
            "adapter": self.rt.active_adapter,
            "checkpoints_ready": self.rt.checkpoints_ready,
            "probe_id": self.active_probe_id,
            "action": action,
            "action_name": act_name,
            "alpha": trace["alpha"],
            "latency_ms": trace["latency_ms"],
            "base_frame": frame_to_data_url(trace["base_frame"]),
            "post_frame": frame_to_data_url(trace["post_frame"]),
            "gt_base_frame": frame_to_data_url(gt_base_frame) if gt_base_frame is not None else None,
            "gt_post_frame": frame_to_data_url(gt_post_frame) if gt_post_frame is not None else None,
            "changed_mask_8x8": trace["changed_mask_8x8"],
            "num_changed_patches": trace["num_changed_patches"],
            "base_centroid": trace["base_centroid"],
            "post_centroid": trace["post_centroid"],
            "dx_shift_px": trace["dx_shift_px"],
            "dy_shift_px": trace["dy_shift_px"],
            "residual_deltas": trace["residual_deltas"],
            "residual_spatial_8x8": trace["residual_spatial_8x8"],
            "kl_curve": trace["kl_curve"],
            "kl_max_curve": trace["kl_max_curve"],
            "lens_changed_counts": trace["lens_changed_counts"],
            "commit_layer": trace["commit_layer"],
            "attn_t_base": trace["attn_t_base"],
            "attn_t_post": trace["attn_t_post"],
            "attn_t_delta": trace["attn_t_delta"],
            "attn_tm1_base": trace["attn_tm1_base"],
            "attn_tm1_post": trace["attn_tm1_post"],
            "attn_tm1_delta": trace["attn_tm1_delta"],
            "head_shift_scores": trace["head_shift_scores"],
            "region_shifts": trace["region_shifts"],
            "narration": narration,
        }

    def reset(self) -> Dict[str, object]:
        self.history.clear()
        self.step_counter = 0
        self.active_probe_id = None
        f0 = self.env.reset(random_spawn=False)
        tok0 = self._encode_frame(f0)
        h = self.rt.model.cfg.history_len
        self.ctx_tokens = np.repeat(tok0[None, :, :], h, axis=0)
        self.ctx_actions = np.zeros((h,), dtype=np.int64)
        self.cur_masks = self.env.get_semantic_masks()
        self.prev_masks = self.cur_masks
        return self.step(0)

    def load_probe(self, probe_id: str) -> Dict[str, object]:
        if not self.rt.probes_meta or self.rt.probes_arrays is None:
            return self.reset()

        match = next((m for m in self.rt.probes_meta if m["id"] == probe_id), None)
        if match is None:
            raise ValueError(f"Unknown probe_id: {probe_id}")

        idx = int(match["index"])
        arr = self.rt.probes_arrays
        h = self.rt.model.cfg.history_len

        ctx_frames = arr["ctx_frames"][idx, -h:]  # (H, 64, 64, 3)
        ctx_actions = arr["ctx_actions"][idx, -h:].astype(np.int64)

        tok_list = [self._encode_frame(ctx_frames[i]) for i in range(h)]
        self.ctx_tokens = np.stack(tok_list, axis=0)
        self.ctx_actions = ctx_actions.copy()

        # Restore simulator to probe's current state
        cs = match["cur_state"]
        self.env.reset(
            state=PlatformerState(
                x=int(cs["x"]),
                y=int(cs["y"]),
                vx=int(cs["vx"]),
                vy=int(cs["vy"]),
                facing=int(cs["facing"]),
                on_ground=bool(cs["on_ground"]),
                step_count=int(cs["step_count"]),
            )
        )
        self.cur_masks = {
            k.removeprefix("mask_t_"): arr[k][idx]
            for k in arr
            if k.startswith("mask_t_")
        }
        self.prev_masks = {
            k.removeprefix("mask_tm1_"): arr[k][idx]
            for k in arr
            if k.startswith("mask_tm1_")
        }

        self.history.clear()
        self.step_counter = 0
        self.active_probe_id = probe_id

        gt_base = arr["gt_base_next"][idx]
        gt_low = arr["gt_low_next"][idx]
        probe_action = int(self.ctx_actions[-1])

        trace = self.rt.tracer.trace_step(
            torch.from_numpy(self.ctx_tokens),
            torch.from_numpy(self.ctx_actions),
            alpha=self.alpha,
            masks_t=self.cur_masks,
            masks_tm1=self.prev_masks,
            include_logit_lens_frames=False,
        )
        payload = self._build_step_payload(0, probe_action, trace, gt_base_frame=gt_base, gt_post_frame=gt_low)
        entry = HistoryEntry(
            step_index=0,
            action=probe_action,
            mode=self.mode,
            probe_id=probe_id,
            hist_tokens=self.ctx_tokens.copy(),
            hist_actions=self.ctx_actions.copy(),
            masks_t=self.cur_masks,
            masks_tm1=self.prev_masks,
            gt_base_frame=gt_base,
            gt_post_frame=gt_low,
            payload=payload,
        )
        self.history.append(entry)
        self.step_counter = 1

        # Advance internal context by 1 step so subsequent keyboard actions continue seamlessly from this probe
        if self.mode == "anchored":
            next_env_frame, _ = self.env.step(probe_action)
            next_tok = self._encode_frame(next_env_frame)
            self.prev_masks = self.cur_masks
            self.cur_masks = self.env.get_semantic_masks()
        else:
            next_tok = trace["post_tokens"].astype(np.int64)
            self.prev_masks = None
            self.cur_masks = None

        self.ctx_tokens = np.concatenate([self.ctx_tokens[1:], next_tok[None, :, :]], axis=0)
        self.ctx_actions = np.concatenate([self.ctx_actions[1:], np.array([probe_action], dtype=np.int64)])
        return payload

    def step(self, action: int) -> Dict[str, object]:
        action = int(action)
        if not (0 <= action < NUM_ACTIONS):
            raise ValueError(f"Invalid action: {action}")

        # Set the action at the final context slot
        step_actions = self.ctx_actions.copy()
        step_actions[-1] = action
        step_tokens = self.ctx_tokens.copy()

        gt_base: Optional[np.ndarray] = None
        gt_post: Optional[np.ndarray] = None
        if self.mode == "anchored":
            env_base = self.env.clone(physics=STANDARD_PHYSICS)
            gt_base, _ = env_base.step(action)
            env_low = self.env.clone(physics=LOW_GRAVITY_PHYSICS)
            gt_post, _ = env_low.step(action)

        trace = self.rt.tracer.trace_step(
            torch.from_numpy(step_tokens),
            torch.from_numpy(step_actions),
            alpha=self.alpha,
            masks_t=self.cur_masks if self.mode == "anchored" else None,
            masks_tm1=self.prev_masks if self.mode == "anchored" else None,
            include_logit_lens_frames=False,
        )

        step_idx = self.step_counter
        payload = self._build_step_payload(step_idx, action, trace, gt_base_frame=gt_base, gt_post_frame=gt_post)
        entry = HistoryEntry(
            step_index=step_idx,
            action=action,
            mode=self.mode,
            probe_id=self.active_probe_id,
            hist_tokens=step_tokens,
            hist_actions=step_actions,
            masks_t=self.cur_masks if self.mode == "anchored" else None,
            masks_tm1=self.prev_masks if self.mode == "anchored" else None,
            gt_base_frame=gt_base,
            gt_post_frame=gt_post,
            payload=payload,
        )
        self.history.append(entry)
        self.step_counter += 1

        # Advance state for the NEXT step
        if self.mode == "anchored":
            # Step the real simulator using the physics matching alpha >= 0.5 vs < 0.5
            self.env.set_physics(LOW_GRAVITY_PHYSICS if self.alpha >= 0.5 else STANDARD_PHYSICS)
            next_frame, _ = self.env.step(action)
            next_tok = self._encode_frame(next_frame)
            self.prev_masks = self.cur_masks
            self.cur_masks = self.env.get_semantic_masks()
        else:
            # Closed-loop Imagination Mode: feed world model's own prediction back as context!
            next_tok = trace["post_tokens"].astype(np.int64)
            self.prev_masks = None
            self.cur_masks = None

        self.ctx_tokens = np.concatenate([self.ctx_tokens[1:], next_tok[None, :, :]], axis=0)
        self.ctx_actions = np.concatenate([step_actions[1:], np.array([0], dtype=np.int64)])
        return payload

    def set_alpha(self, alpha: float, step_index: Optional[int] = None) -> Dict[str, object]:
        self.alpha = float(np.clip(alpha, 0.0, 1.5))
        entry = self._get_entry(step_index)
        if entry is None:
            return self.reset()

        trace = self.rt.tracer.trace_step(
            torch.from_numpy(entry.hist_tokens),
            torch.from_numpy(entry.hist_actions),
            alpha=self.alpha,
            masks_t=entry.masks_t,
            masks_tm1=entry.masks_tm1,
            include_logit_lens_frames=False,
        )
        payload = self._build_step_payload(
            entry.step_index,
            entry.action,
            trace,
            gt_base_frame=entry.gt_base_frame,
            gt_post_frame=entry.gt_post_frame,
        )
        payload["history_length"] = len(self.history)
        entry.payload = payload
        return payload

    def set_mode(self, mode: str) -> Dict[str, object]:
        if mode not in ("anchored", "imagination"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        entry = self._get_entry(None)
        if entry is None:
            return self.reset()
        payload = dict(entry.payload)
        payload["mode"] = self.mode
        return payload

    def scrub(self, step_index: int) -> Dict[str, object]:
        entry = self._get_entry(step_index)
        if entry is None:
            raise ValueError(f"Step {step_index} not in history buffer")
        payload = dict(entry.payload)
        payload["history_length"] = len(self.history)
        return payload

    def inspect(
        self,
        step_index: Optional[int] = None,
        query_patch: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, object]:
        entry = self._get_entry(step_index)
        if entry is None:
            raise ValueError("No step available to inspect")

        trace = self.rt.tracer.trace_step(
            torch.from_numpy(entry.hist_tokens),
            torch.from_numpy(entry.hist_actions),
            alpha=self.alpha,
            masks_t=entry.masks_t,
            masks_tm1=entry.masks_tm1,
            include_logit_lens_frames=True,
            query_patch=query_patch,
        )
        ll = trace["logit_lens_frames"]
        assert ll is not None
        return {
            "type": "inspect",
            "step_index": entry.step_index,
            "alpha": trace["alpha"],
            "commit_layer": trace["commit_layer"],
            "kl_curve": trace["kl_curve"],
            "kl_max_curve": trace["kl_max_curve"],
            "lens_changed_counts": trace["lens_changed_counts"],
            "logit_lens_base_frames": [frame_to_data_url(f) for f in ll["base"]],
            "logit_lens_post_frames": [frame_to_data_url(f) for f in ll["post"]],
            "query_patch": list(query_patch) if query_patch is not None else None,
            "patch_attn_t": trace["patch_attn_t"],
            "patch_attn_tm1": trace["patch_attn_tm1"],
        }

    def _get_entry(self, step_index: Optional[int]) -> Optional[HistoryEntry]:
        if not self.history:
            return None
        if step_index is None:
            return self.history[-1]
        for entry in reversed(self.history):
            if entry.step_index == step_index:
                return entry
        return self.history[-1]

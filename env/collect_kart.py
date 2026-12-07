"""Deterministic dataset and counterfactual cornering probe collector for Mario Kart (MK64 vs MK8D)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from env.kart import (
    KART_ACTION_DRIFT_L,
    KART_ACTION_DRIFT_R,
    KART_ACTION_GAS,
    KART_ACTION_LEFT,
    KART_ACTION_RIGHT,
    MK64_PHYSICS,
    MK8D_PHYSICS,
    KartEnv,
    KartPhysicsConfig,
    KartState,
)


def _sample_racing_action(rng: np.random.Generator, env: KartEnv, preferred_ccw: bool) -> int:
    """Scripted racing driver that steers around the circuit, drifts corners, and tests off-road cuts."""
    s = env.state
    # Target tangent angle around center (31.5, 31.5)
    rx = s.x - 31.5
    ry = s.y - 31.5
    ccw_tangent = math.atan2(-rx, ry)
    target_angle = ccw_tangent if preferred_ccw else (ccw_tangent + math.pi)
    # Slight radial pull back toward centerline radius (~20px)
    rad = math.hypot(rx, ry)
    if rad > 23.0:
        # Too far out -> steer inward
        inward = math.atan2(-ry, -rx)
        target_angle = math.atan2(
            0.7 * math.sin(target_angle) + 0.3 * math.sin(inward),
            0.7 * math.cos(target_angle) + 0.3 * math.cos(inward),
        )
    elif rad < 15.0:
        outward = math.atan2(ry, rx)
        target_angle = math.atan2(
            0.7 * math.sin(target_angle) + 0.3 * math.sin(outward),
            0.7 * math.cos(target_angle) + 0.3 * math.cos(outward),
        )

    diff = ((target_angle - s.angle + math.pi) % (2.0 * math.pi)) - math.pi

    # Exploration noise so both normal steering and drifting are richly sampled
    u = float(rng.random())
    if u < 0.12:
        return int(rng.integers(0, 5))

    if diff < -0.22:
        return KART_ACTION_DRIFT_L if u < 0.62 else KART_ACTION_LEFT
    if diff > 0.22:
        return KART_ACTION_DRIFT_R if u < 0.62 else KART_ACTION_RIGHT
    return KART_ACTION_GAS


def collect_kart_episodes(
    physics: KartPhysicsConfig,
    num_episodes: int,
    episode_len: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    env = KartEnv(physics=physics, seed=seed)

    frames = np.zeros((num_episodes, episode_len + 1, 64, 64, 3), dtype=np.uint8)
    actions = np.zeros((num_episodes, episode_len), dtype=np.uint8)

    for ep in range(num_episodes):
        ep_seed = int(rng.integers(0, 1_000_000))
        frame = env.reset(seed=ep_seed, random_spawn=(ep > 0))
        frames[ep, 0] = frame
        ccw = float(rng.random()) < 0.85

        for t in range(episode_len):
            act = _sample_racing_action(rng, env, preferred_ccw=ccw)
            next_frame, _ = env.step(act)
            actions[ep, t] = act
            frames[ep, t + 1] = next_frame

    return {"frames": frames, "actions": actions}


def _build_kart_probe(
    probe_id: str,
    category: str,
    title: str,
    description: str,
    start_state: KartState,
    warmup_actions: List[int],
    probe_action: int,
    history_len: int = 3,
) -> Dict[str, object]:
    env = KartEnv(physics=MK64_PHYSICS)
    f0 = env.reset(state=start_state)
    frames_hist = [f0]
    actions_hist: List[int] = []
    states_hist = [env.state.clone()]

    assert len(warmup_actions) >= history_len - 1
    for act in warmup_actions:
        f, _ = env.step(act)
        frames_hist.append(f)
        actions_hist.append(act)
        states_hist.append(env.state.clone())

    ctx_frames = np.stack(frames_hist[-history_len:], axis=0)
    ctx_actions = np.array(actions_hist[-(history_len - 1) :] + [probe_action], dtype=np.uint8)
    cur_state = states_hist[-1]
    prev_state = states_hist[-2]

    env_cur = KartEnv(physics=MK64_PHYSICS)
    env_cur.reset(state=cur_state)
    masks_t = env_cur.get_semantic_masks()

    env_prev = KartEnv(physics=MK64_PHYSICS)
    env_prev.reset(state=prev_state)
    masks_tm1 = env_prev.get_semantic_masks()

    env_64 = KartEnv(physics=MK64_PHYSICS)
    env_64.reset(state=cur_state)
    gt_64, _ = env_64.step(probe_action)

    env_8d = KartEnv(physics=MK8D_PHYSICS)
    env_8d.reset(state=cur_state)
    gt_8d, _ = env_8d.step(probe_action)

    dx = env_8d.state.x - env_64.state.x
    dy = env_8d.state.y - env_64.state.y
    dist_shift = float(math.hypot(dx, dy))

    return {
        "id": probe_id,
        "category": category,
        "title": title,
        "description": description,
        "ctx_frames": ctx_frames,
        "ctx_actions": ctx_actions,
        "gt_base_next": gt_64,
        "gt_low_next": gt_8d,
        "cur_state": cur_state.to_dict(),
        "prev_state": prev_state.to_dict(),
        "base_next_state": env_64.state.to_dict(),
        "low_next_state": env_8d.state.to_dict(),
        "gt_dy_shift": round(float(dist_shift if dist_shift > 0.35 else 0.0), 2),
        "masks_t": masks_t,
        "masks_tm1": masks_tm1,
    }


def build_kart_probe_suite() -> Tuple[Dict[str, np.ndarray], List[Dict[str, object]]]:
    """Create 20 curated racing counterfactual probes (hairpin drifts, apex cuts, mini-turbo, off-road, straights)."""
    specs = [
        # 1. Hairpin Drift Entry (5 probes)
        ("drift_br_corner", "hairpin_drift", "Bottom-Right Corner Drift", "Entering bottom-right hairpin at full speed with DRIFT_L.", KartState(38.0, 51.0, 3.2, 0.0, 0.0, 0, 0, 0), [0, 3], KART_ACTION_DRIFT_L),
        ("drift_tr_corner", "hairpin_drift", "Top-Right Hairpin Drift", "Heading up right straight into top-right corner with DRIFT_L.", KartState(51.0, 26.0, 0.0, -3.2, -math.pi / 2, 0, 0, 0), [0, 3], KART_ACTION_DRIFT_L),
        ("drift_tl_corner", "hairpin_drift", "Top-Left Corner Drift", "Heading left along top straight into top-left corner.", KartState(25.0, 12.5, -3.2, 0.0, math.pi, 0, 0, 0), [0, 3], KART_ACTION_DRIFT_L),
        ("drift_bl_corner", "hairpin_drift", "Bottom-Left Corner Drift", "Descending left straight into bottom-left corner.", KartState(12.5, 38.0, 0.0, 3.2, math.pi / 2, 0, 0, 0), [0, 3], KART_ACTION_DRIFT_L),
        ("drift_cw_right", "hairpin_drift", "Clockwise Right Drift", "Clockwise hairpin drift using DRIFT_R.", KartState(26.0, 51.0, -3.2, 0.0, math.pi, 0, 0, 0), [0, 4], KART_ACTION_DRIFT_R),
        # 2. Mini-Turbo Release (4 probes)
        ("mt_release_br", "mini_turbo", "Mini-Turbo Exit (BR)", "Releasing a charged drift on corner exit -> Switch boost vs N64 coast.", KartState(45.0, 48.0, 2.5, -1.8, -0.7, -1, 2, 0), [3, 3], KART_ACTION_GAS),
        ("mt_release_tr", "mini_turbo", "Mini-Turbo Exit (TR)", "Releasing charged drift onto top straightaway.", KartState(48.0, 18.0, -1.8, -2.5, -2.3, -1, 2, 0), [3, 3], KART_ACTION_GAS),
        ("mt_release_tl", "mini_turbo", "Mini-Turbo Exit (TL)", "Releasing charged drift down left straightaway.", KartState(18.0, 16.0, -2.5, 1.8, 2.3, -1, 2, 0), [3, 3], KART_ACTION_GAS),
        ("mt_release_bl", "mini_turbo", "Mini-Turbo Exit (BL)", "Releasing charged drift onto start/finish straight.", KartState(16.0, 46.0, 1.8, 2.5, 0.8, -1, 2, 0), [3, 3], KART_ACTION_GAS),
        # 3. High-Speed Grip Steer (4 probes)
        ("grip_steer_br", "apex_steer", "No-Drift Corner Steer (BR)", "Normal STEER_L at speed -> N64 washes wide, MK8D grips.", KartState(42.0, 51.0, 3.3, 0.0, 0.0, 0, 0, 0), [0, 1], KART_ACTION_LEFT),
        ("grip_steer_tr", "apex_steer", "No-Drift Corner Steer (TR)", "Normal STEER_L entering top-right turn.", KartState(51.0, 22.0, 0.0, -3.3, -math.pi / 2, 0, 0, 0), [0, 1], KART_ACTION_LEFT),
        ("grip_steer_tl", "apex_steer", "No-Drift Corner Steer (TL)", "Normal STEER_L entering top-left turn.", KartState(22.0, 12.5, -3.3, 0.0, math.pi, 0, 0, 0), [0, 1], KART_ACTION_LEFT),
        ("grip_steer_bl", "apex_steer", "No-Drift Corner Steer (BL)", "Normal STEER_L entering bottom-left turn.", KartState(12.5, 42.0, 0.0, 3.3, math.pi / 2, 0, 0, 0), [0, 1], KART_ACTION_LEFT),
        # 4. Off-Road Grass Recovery (3 probes)
        ("offroad_outer_br", "offroad_drag", "Outer Grass Wash-Out", "Wide in outer grass -> N64 mud drag vs MK8D recovery.", KartState(55.0, 54.0, 2.6, -1.0, -0.5, 0, 0, 0), [0, 1], KART_ACTION_LEFT),
        ("offroad_apex_cut", "offroad_drag", "Inner Apex Grass Cut", "Cutting across inner island grass with throttle.", KartState(38.0, 39.0, 2.6, -1.6, -0.6, 0, 0, 0), [0, 0], KART_ACTION_GAS),
        ("offroad_top_grass", "offroad_drag", "Top Outer Grass Recovery", "Recovering from top outer grass back to asphalt.", KartState(32.0, 5.5, -2.5, 0.5, 2.8, 0, 0, 0), [0, 1], KART_ACTION_LEFT),
        # 5. Straightaway Invariance Controls (4 probes - minimal lateral difference)
        ("straight_bottom", "straight_control", "Start/Finish Straight (Control)", "Full-throttle straight line across start/finish.", KartState(24.0, 51.0, 3.4, 0.0, 0.0, 0, 0, 0), [0, 0], KART_ACTION_GAS),
        ("straight_top", "straight_control", "Back Straightaway (Control)", "Full-throttle straight line along top straight.", KartState(39.0, 12.5, -3.4, 0.0, math.pi, 0, 0, 0), [0, 0], KART_ACTION_GAS),
        ("straight_right", "straight_control", "Right Straightaway (Control)", "Heading straight up the right side.", KartState(51.0, 38.0, 0.0, -3.4, -math.pi / 2, 0, 0, 0), [0, 0], KART_ACTION_GAS),
        ("straight_left", "straight_control", "Left Straightaway (Control)", "Heading straight down the left side.", KartState(12.5, 25.0, 0.0, 3.4, math.pi / 2, 0, 0, 0), [0, 0], KART_ACTION_GAS),
    ]

    probes = [_build_kart_probe(*spec) for spec in specs]
    arrays: Dict[str, np.ndarray] = {
        "ctx_frames": np.stack([p["ctx_frames"] for p in probes], axis=0),
        "ctx_actions": np.stack([p["ctx_actions"] for p in probes], axis=0),
        "gt_base_next": np.stack([p["gt_base_next"] for p in probes], axis=0),
        "gt_low_next": np.stack([p["gt_low_next"] for p in probes], axis=0),
    }
    for k in probes[0]["masks_t"].keys():
        arrays[f"mask_t_{k}"] = np.stack([p["masks_t"][k] for p in probes], axis=0)
        arrays[f"mask_tm1_{k}"] = np.stack([p["masks_tm1"][k] for p in probes], axis=0)

    meta = [
        {
            "index": i,
            "id": p["id"],
            "category": p["category"],
            "title": p["title"],
            "description": p["description"],
            "cur_state": p["cur_state"],
            "prev_state": p["prev_state"],
            "base_next_state": p["base_next_state"],
            "low_next_state": p["low_next_state"],
            "gt_dy_shift": p["gt_dy_shift"],
        }
        for i, p in enumerate(probes)
    ]
    return arrays, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Mario Kart (MK64 vs MK8D) trajectories and probes.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/kart"))
    parser.add_argument("--base-episodes", type=int, default=450)
    parser.add_argument("--shift-episodes", type=int, default=220)
    parser.add_argument("--episode-len", type=int, default=64)
    parser.add_argument("--seed", type=int, default=77)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[kart-collect] Generating {args.base_episodes} MK64 (N64) episodes...")
    mk64 = collect_kart_episodes(MK64_PHYSICS, args.base_episodes, args.episode_len, seed=args.seed)
    np.savez_compressed(args.out_dir / "base_episodes.npz", **mk64)

    print(f"[kart-collect] Generating {args.shift_episodes} MK8D (Switch) episodes...")
    mk8d = collect_kart_episodes(MK8D_PHYSICS, args.shift_episodes, args.episode_len, seed=args.seed + 10_000)
    np.savez_compressed(args.out_dir / "mk8d_episodes.npz", **mk8d)

    print("[kart-collect] Building 20 racing counterfactual probes...")
    arrays, meta = build_kart_probe_suite()
    np.savez_compressed(args.out_dir / "probe_suite.npz", **arrays)
    (args.out_dir / "probe_metadata.json").write_text(json.dumps(meta, indent=2))

    div = sum(1 for m in meta if m["gt_dy_shift"] > 0)
    print(f"[kart-collect] Done! MK64={mk64['frames'].shape}, MK8D={mk8d['frames'].shape}, Probes={len(meta)} ({div} divergent)")


if __name__ == "__main__":
    main()

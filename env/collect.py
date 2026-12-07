"""Deterministic dataset and counterfactual probe collector for world-lens."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from env.platformer import (
    ACTION_JUMP,
    ACTION_LEFT,
    ACTION_NOOP,
    ACTION_RIGHT,
    LOW_GRAVITY_PHYSICS,
    STANDARD_PHYSICS,
    PhysicsConfig,
    PlatformerEnv,
    PlatformerState,
)


def _sample_exploration_action(
    rng: np.random.Generator,
    env: PlatformerEnv,
    preferred_dir: int,
    step_idx: int,
) -> int:
    """Scripted exploration policy covering jumps, arcs, platform landings, and idle pauses."""
    s = env.state
    # Flip direction near walls
    if s.x <= 8:
        preferred_dir = ACTION_RIGHT
    elif s.x >= 49:
        preferred_dir = ACTION_LEFT

    u = float(rng.random())
    if s.on_ground:
        # Frequent jumping so vertical physics is heavily represented
        if u < 0.34:
            return ACTION_JUMP
        if u < 0.72:
            return preferred_dir
        if u < 0.86:
            return ACTION_NOOP
        return ACTION_LEFT if preferred_dir == ACTION_RIGHT else ACTION_RIGHT
    else:
        # Airborne: mix coasting (NOOP) and air-steering
        if u < 0.45:
            return ACTION_NOOP
        if u < 0.80:
            return preferred_dir
        if u < 0.92:
            return ACTION_LEFT if preferred_dir == ACTION_RIGHT else ACTION_RIGHT
        return ACTION_JUMP  # Tests NOOP-equivalent jump press mid-air


def collect_episodes(
    physics: PhysicsConfig,
    num_episodes: int,
    episode_len: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Collect deterministic episodes of shape (N, T+1, 64, 64, 3) frames and (N, T) actions."""
    rng = np.random.default_rng(seed)
    env = PlatformerEnv(physics=physics, seed=seed)

    frames = np.zeros((num_episodes, episode_len + 1, 64, 64, 3), dtype=np.uint8)
    actions = np.zeros((num_episodes, episode_len), dtype=np.uint8)

    for ep in range(num_episodes):
        ep_seed = int(rng.integers(0, 1_000_000))
        frame = env.reset(seed=ep_seed, random_spawn=(ep > 0))
        frames[ep, 0] = frame
        preferred_dir = ACTION_RIGHT if int(rng.integers(0, 2)) == 0 else ACTION_LEFT

        for t in range(episode_len):
            if t % 12 == 0 and float(rng.random()) < 0.4:
                preferred_dir = ACTION_LEFT if preferred_dir == ACTION_RIGHT else ACTION_RIGHT
            act = _sample_exploration_action(rng, env, preferred_dir, t)
            next_frame, _ = env.step(act)
            actions[ep, t] = act
            frames[ep, t + 1] = next_frame

    return {"frames": frames, "actions": actions}


def _build_probe_from_script(
    probe_id: str,
    category: str,
    title: str,
    description: str,
    start_state: PlatformerState,
    warmup_actions: List[int],
    probe_action: int,
    history_len: int = 4,
) -> Dict[str, object]:
    """Roll out a shared history under Standard physics, then branch Base vs Low-Gravity on probe_action."""
    env = PlatformerEnv(physics=STANDARD_PHYSICS)
    f0 = env.reset(state=start_state)

    frames_hist: List[np.ndarray] = [f0]
    actions_hist: List[int] = []
    states_hist: List[PlatformerState] = [env.state.clone()]

    # Pad warmup actions if shorter than history_len - 1
    assert len(warmup_actions) >= history_len - 1
    for act in warmup_actions:
        f, _ = env.step(act)
        frames_hist.append(f)
        actions_hist.append(act)
        states_hist.append(env.state.clone())

    # Take last history_len frames and last (history_len - 1) actions + probe_action
    ctx_frames = np.stack(frames_hist[-history_len:], axis=0)  # (H, 64, 64, 3)
    ctx_actions = np.array(actions_hist[-(history_len - 1) :] + [probe_action], dtype=np.uint8)
    cur_state = states_hist[-1]
    prev_state = states_hist[-2]

    # Compute semantic masks for frame t and frame t-1
    env_cur = PlatformerEnv(physics=STANDARD_PHYSICS)
    env_cur.reset(state=cur_state)
    masks_t = env_cur.get_semantic_masks()

    env_prev = PlatformerEnv(physics=STANDARD_PHYSICS)
    env_prev.reset(state=prev_state)
    masks_tm1 = env_prev.get_semantic_masks()

    # Branch: Base vs Low Gravity for 1-step AND 4-step counterfactual ground truth
    env_base = PlatformerEnv(physics=STANDARD_PHYSICS)
    env_base.reset(state=cur_state)
    gt_base_1, _ = env_base.step(probe_action)
    base_state_1 = env_base.state.clone()

    env_low = PlatformerEnv(physics=LOW_GRAVITY_PHYSICS)
    env_low.reset(state=cur_state)
    gt_low_1, _ = env_low.step(probe_action)
    low_state_1 = env_low.state.clone()

    return {
        "id": probe_id,
        "category": category,
        "title": title,
        "description": description,
        "ctx_frames": ctx_frames,
        "ctx_actions": ctx_actions,
        "gt_base_next": gt_base_1,
        "gt_low_next": gt_low_1,
        "cur_state": cur_state.to_dict(),
        "prev_state": prev_state.to_dict(),
        "base_next_state": base_state_1.to_dict(),
        "low_next_state": low_state_1.to_dict(),
        "masks_t": masks_t,
        "masks_tm1": masks_tm1,
    }


def build_probe_suite() -> Tuple[Dict[str, np.ndarray], List[Dict[str, object]]]:
    """Create 24 curated counterfactual probes across jump, airborne, apex, fall, and floor regimes."""
    specs = [
        # 1. Jump launch from floor (4 probes)
        ("jump_center", "jump_launch", "Center Floor Jump", "Standing jump from arena center.", PlatformerState(28, 49, 0, 0, 1, True), [0, 0, 0], ACTION_JUMP),
        ("jump_run_right", "jump_launch", "Running Jump Right", "Sprint right then launch toward high platform.", PlatformerState(22, 49, 0, 0, 1, True), [2, 2, 2], ACTION_JUMP),
        ("jump_run_left", "jump_launch", "Running Jump Left", "Sprint left then launch toward left platform.", PlatformerState(38, 49, 0, 0, -1, True), [1, 1, 1], ACTION_JUMP),
        ("jump_under_high", "jump_launch", "Jump Below High Platform", "Standing jump directly under right high platform.", PlatformerState(44, 49, 0, 0, 1, True), [0, 0, 0], ACTION_JUMP),
        # 2. Airborne ascent (5 probes)
        ("ascent_early", "airborne_ascent", "Early Ascent (t+1)", "One frame after jump launch, rising rapidly.", PlatformerState(28, 49, 0, 0, 1, True), [0, 0, ACTION_JUMP], ACTION_NOOP),
        ("ascent_mid", "airborne_ascent", "Mid Ascent (t+2)", "Two frames into jump, gravity decelerating climb.", PlatformerState(28, 49, 0, 0, 1, True), [0, ACTION_JUMP, 0], ACTION_NOOP),
        ("ascent_right_arc", "airborne_ascent", "Rightward Jump Arc", "Rising diagonally right toward upper platform.", PlatformerState(26, 49, 1, 0, 1, True), [2, ACTION_JUMP, 2], ACTION_RIGHT),
        ("ascent_left_arc", "airborne_ascent", "Leftward Jump Arc", "Rising diagonally left toward mid platform.", PlatformerState(34, 49, -1, 0, -1, True), [1, ACTION_JUMP, 1], ACTION_LEFT),
        ("ascent_from_plat", "airborne_ascent", "Platform Jump Ascent", "Launching upward from the left mid-platform.", PlatformerState(16, 35, 0, 0, 1, True), [0, 0, ACTION_JUMP], ACTION_RIGHT),
        # 3. Apex transition (4 probes)
        ("apex_center", "apex_transition", "Jump Apex (Center)", "Near peak of jump where Standard reverses downward.", PlatformerState(28, 49, 0, 0, 1, True), [ACTION_JUMP, 0, 0], ACTION_NOOP),
        ("apex_right_steer", "apex_transition", "Apex Steering Right", "Near jump peak while steering right.", PlatformerState(24, 49, 1, 0, 1, True), [ACTION_JUMP, 2, 2], ACTION_RIGHT),
        ("apex_left_steer", "apex_transition", "Apex Steering Left", "Near jump peak while steering left.", PlatformerState(36, 49, -1, 0, -1, True), [ACTION_JUMP, 1, 1], ACTION_LEFT),
        ("apex_high_drop", "apex_transition", "High Altitude Crest", "High mid-air crest in open sky.", PlatformerState(28, 18, 0, -5, 1, False), [0, 0, 0], ACTION_NOOP),
        # 4. Freefall (5 probes)
        ("fall_center", "freefall", "Vertical Freefall", "Falling from mid-air toward floor.", PlatformerState(28, 12, 0, -2, 1, False), [0, 0, 0], ACTION_NOOP),
        ("fall_from_high_plat", "freefall", "Drop Off High Platform", "Stepping off the left edge of the high platform.", PlatformerState(39, 19, -2, 0, -1, True), [1, 1, 1], ACTION_NOOP),
        ("fall_from_left_plat", "freefall", "Drop Off Mid Platform", "Stepping off the right edge of the left platform.", PlatformerState(21, 35, 1, 0, 1, True), [2, 2, 2], ACTION_NOOP),
        ("fall_fast_right", "freefall", "Diagonal Descent Right", "Descending with rightward momentum.", PlatformerState(20, 14, 2, -2, 1, False), [2, 0, 0], ACTION_RIGHT),
        ("fall_fast_left", "freefall", "Diagonal Descent Left", "Descending with leftward momentum.", PlatformerState(38, 12, -2, -2, -1, False), [1, 0, 0], ACTION_LEFT),
        # 5. Ground control / invariance probes (6 probes - Base and Low-G MUST agree!)
        ("floor_idle", "floor_walk", "Floor Idle (Control)", "Standing still on floor; Base and Low-G identical.", PlatformerState(28, 49, 0, 0, 1, True), [0, 0, 0], ACTION_NOOP),
        ("floor_walk_right", "floor_walk", "Floor Walk Right (Control)", "Running right on floor; zero gravity effect.", PlatformerState(14, 49, 0, 0, 1, True), [2, 2, 2], ACTION_RIGHT),
        ("floor_walk_left", "floor_walk", "Floor Walk Left (Control)", "Running left on floor; zero gravity effect.", PlatformerState(46, 49, 0, 0, -1, True), [1, 1, 1], ACTION_LEFT),
        ("floor_brake", "floor_walk", "Floor Braking (Control)", "Decelerating via friction on floor.", PlatformerState(24, 49, 3, 0, 1, True), [2, 0, 0], ACTION_NOOP),
        ("plat_walk_left", "platform_landing", "Mid-Platform Walk (Control)", "Walking across left raised platform.", PlatformerState(10, 35, 1, 0, 1, True), [2, 2, 0], ACTION_RIGHT),
        ("plat_stand_high", "platform_landing", "High-Platform Idle (Control)", "Standing on right high platform.", PlatformerState(44, 19, 0, 0, -1, True), [0, 0, 0], ACTION_NOOP),
    ]

    probes = [_build_probe_from_script(*spec) for spec in specs]

    arrays: Dict[str, np.ndarray] = {
        "ctx_frames": np.stack([p["ctx_frames"] for p in probes], axis=0),
        "ctx_actions": np.stack([p["ctx_actions"] for p in probes], axis=0),
        "gt_base_next": np.stack([p["gt_base_next"] for p in probes], axis=0),
        "gt_low_next": np.stack([p["gt_low_next"] for p in probes], axis=0),
    }

    mask_keys = list(probes[0]["masks_t"].keys())
    for k in mask_keys:
        arrays[f"mask_t_{k}"] = np.stack([p["masks_t"][k] for p in probes], axis=0)
        arrays[f"mask_tm1_{k}"] = np.stack([p["masks_tm1"][k] for p in probes], axis=0)

    metadata = [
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
            "gt_pixel_diff_mean": float(
                np.abs(p["gt_low_next"].astype(np.float32) - p["gt_base_next"].astype(np.float32)).mean()
            ),
            "gt_dy_shift": int(p["low_next_state"]["y"] - p["base_next_state"]["y"]),
        }
        for i, p in enumerate(probes)
    ]
    return arrays, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect deterministic platformer datasets and probes.")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--base-episodes", type=int, default=450)
    parser.add_argument("--low-episodes", type=int, default=200)
    parser.add_argument("--episode-len", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[collect] Generating {args.base_episodes} Standard Physics episodes (len={args.episode_len})...")
    base_data = collect_episodes(STANDARD_PHYSICS, args.base_episodes, args.episode_len, seed=args.seed)
    np.savez_compressed(args.out_dir / "base_episodes.npz", **base_data)

    print(f"[collect] Generating {args.low_episodes} Low-Gravity episodes (len={args.episode_len})...")
    low_data = collect_episodes(LOW_GRAVITY_PHYSICS, args.low_episodes, args.episode_len, seed=args.seed + 10_000)
    np.savez_compressed(args.out_dir / "low_gravity_episodes.npz", **low_data)

    print("[collect] Building 24 counterfactual probes...")
    probe_arrays, probe_meta = build_probe_suite()
    np.savez_compressed(args.out_dir / "probe_suite.npz", **probe_arrays)
    (args.out_dir / "probe_metadata.json").write_text(json.dumps(probe_meta, indent=2))

    divergent = sum(1 for m in probe_meta if m["gt_dy_shift"] != 0)
    control = len(probe_meta) - divergent
    print(
        f"[collect] Done! Base={base_data['frames'].shape}, Low-G={low_data['frames'].shape}, "
        f"Probes={len(probe_meta)} ({divergent} divergent, {control} invariance controls)."
    )


if __name__ == "__main__":
    main()

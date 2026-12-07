"""Verification tests for Mario Kart (MK64 vs MK8D) environment, physics separation, and semantic masks."""

import math
import numpy as np

from env.kart import (
    GRID_SIZE,
    KART_ACTION_DRIFT_L,
    KART_ACTION_GAS,
    MK64_PHYSICS,
    MK8D_PHYSICS,
    KartEnv,
    KartState,
    estimate_kart_centroid,
)


def test_kart_determinism_and_cornering_divergence() -> None:
    start = KartState(x=38.0, y=51.0, vx=3.2, vy=0.0, angle=0.0, drift_dir=0, drift_charge=0, boost_timer=0)
    e1 = KartEnv(physics=MK64_PHYSICS)
    e2 = KartEnv(physics=MK64_PHYSICS)
    assert np.array_equal(e1.reset(state=start), e2.reset(state=start))

    # Compare MK64 vs MK8D through a 5-step hairpin drift + mini-turbo release
    e64 = KartEnv(physics=MK64_PHYSICS)
    e8d = KartEnv(physics=MK8D_PHYSICS)
    e64.reset(state=start)
    e8d.reset(state=start)

    actions = [KART_ACTION_DRIFT_L, KART_ACTION_DRIFT_L, KART_ACTION_DRIFT_L, KART_ACTION_GAS, KART_ACTION_GAS]
    for a in actions:
        e64.step(a)
        e8d.step(a)

    # MK8D carves much tighter inward (smaller x, smaller y) and gets mini-turbo speed!
    sep = math.hypot(e8d.state.x - e64.state.x, e8d.state.y - e64.state.y)
    assert sep > 4.0, f"Expected strong MK64 vs MK8D cornering separation, got {sep:.2f} px"
    assert e8d.state.x < e64.state.x - 2.0, "MK8D should carve tighter inward than MK64 oversteer"


def test_kart_semantic_masks_and_centroid() -> None:
    env = KartEnv(physics=MK8D_PHYSICS)
    frame = env.reset()
    masks = env.get_semantic_masks()
    for name, m in masks.items():
        assert m.shape == (GRID_SIZE, GRID_SIZE), f"Bad shape for {name}"

    cx, cy = estimate_kart_centroid(frame)
    assert abs(cx - env.state.x) < 3.0
    assert abs(cy - env.state.y) < 3.0
    assert masks["player"][int(cy) // 8, int(cx) // 8] == 1.0
    assert masks["floor_below_player"].sum() > 0  # apex curbs present
    assert masks["walls"].sum() > 0  # outer grass present

"""Milestone 1 verification: platformer determinism, mask alignment, and VQ-VAE quality."""

from pathlib import Path

import numpy as np
import torch

from env.platformer import (
    ACTION_JUMP,
    ACTION_NOOP,
    ACTION_RIGHT,
    GRID_SIZE,
    IMAGE_SIZE,
    LOW_GRAVITY_PHYSICS,
    PATCH_SIZE,
    STANDARD_PHYSICS,
    PlatformerEnv,
    PlatformerState,
    estimate_player_centroid,
)
from env.vqvae import compute_psnr, get_device, load_vqvae


def test_platformer_determinism_and_gravity_divergence() -> None:
    env_a = PlatformerEnv(physics=STANDARD_PHYSICS, seed=123)
    env_b = PlatformerEnv(physics=STANDARD_PHYSICS, seed=123)
    f_a = env_a.reset(seed=7, random_spawn=True)
    f_b = env_b.reset(seed=7, random_spawn=True)
    assert np.array_equal(f_a, f_b)

    actions = [ACTION_RIGHT, ACTION_RIGHT, ACTION_JUMP, ACTION_NOOP, ACTION_NOOP, ACTION_NOOP]
    for a in actions:
        fa, _ = env_a.step(a)
        fb, _ = env_b.step(a)
        assert np.array_equal(fa, fb)

    # Compare Standard vs Low-Gravity jump trajectory from identical state
    start = PlatformerState(x=28, y=49, vx=0, vy=0, facing=1, on_ground=True)
    e_std = PlatformerEnv(physics=STANDARD_PHYSICS)
    e_low = PlatformerEnv(physics=LOW_GRAVITY_PHYSICS)
    e_std.reset(state=start)
    e_low.reset(state=start)

    e_std.step(ACTION_JUMP)
    e_low.step(ACTION_JUMP)
    # Guaranteed 1-pixel divergence on the very first jump step!
    assert e_low.state.y < e_std.state.y

    min_y_std = e_std.state.y
    min_y_low = e_low.state.y
    for _ in range(10):
        e_std.step(ACTION_NOOP)
        e_low.step(ACTION_NOOP)
        min_y_std = min(min_y_std, e_std.state.y)
        min_y_low = min(min_y_low, e_low.state.y)

    # Low-gravity jumps substantially higher (reaches high platform y=19, Standard stays ~33)
    assert min_y_low <= 16
    assert min_y_std >= 30
    assert (min_y_std - min_y_low) >= 15


def test_semantic_masks_align_with_pixel_grid() -> None:
    env = PlatformerEnv(physics=STANDARD_PHYSICS)
    frame = env.reset(state=PlatformerState(x=28, y=49, vx=0, vy=0, facing=1, on_ground=True))
    masks = env.get_semantic_masks()

    for name, m in masks.items():
        assert m.shape == (GRID_SIZE, GRID_SIZE), f"Bad mask shape for {name}"

    cx, cy = estimate_player_centroid(frame)
    pr = int(cy) // PATCH_SIZE
    pc = int(cx) // PATCH_SIZE
    assert masks["player"][pr, pc] == 1.0
    assert masks["floor"][GRID_SIZE - 1, :].all()
    assert masks["air_above_player"][pr - 1, pc] == 1.0


def test_vqvae_checkpoint_reconstruction_and_utilization() -> None:
    ckpt_path = Path("checkpoints/vqvae.pt")
    assert ckpt_path.exists(), "Run `python -m env.train_vqvae` first"
    data_dir = Path("data")
    assert (data_dir / "base_episodes_tokens.npz").exists()
    assert (data_dir / "low_gravity_episodes_tokens.npz").exists()
    assert (data_dir / "probe_suite_tokens.npz").exists()

    device = get_device()
    model = load_vqvae(str(ckpt_path), device=device)

    base_frames = np.load(data_dir / "base_episodes.npz")["frames"][:20, :16].reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 3)
    low_frames = np.load(data_dir / "low_gravity_episodes.npz")["frames"][:20, :16].reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 3)

    with torch.no_grad():
        xb = torch.from_numpy(base_frames).permute(0, 3, 1, 2).to(device, torch.float32) / 255.0
        xl = torch.from_numpy(low_frames).permute(0, 3, 1, 2).to(device, torch.float32) / 255.0
        rb, ib, _, _ = model(xb)
        rl, il, _, _ = model(xl)

        psnr_base = compute_psnr(rb, xb)
        psnr_low = compute_psnr(rl, xl)

        # Deterministic encode -> decode roundtrip
        ib2 = model.encode(xb)
        assert torch.equal(ib, ib2)
        rb_dec = model.decode_tokens(ib)
        assert torch.allclose(rb, rb_dec, atol=1e-5)

        used = torch.unique(torch.cat([ib.flatten(), il.flatten()])).numel()
        util = used / model.cfg.num_embeddings

    assert psnr_base > 30.0, f"Base PSNR too low: {psnr_base:.2f} dB"
    assert psnr_low > 30.0, f"Low-G PSNR too low: {psnr_low:.2f} dB"
    assert util > 0.45, f"Severe codebook collapse: {util * 100:.1f}% active on sample"

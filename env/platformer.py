"""Deterministic 64x64 RGB 2D pixel platformer with surgical physics toggles and 8x8 semantic masks.

Exact integer pixel physics ensures that a short frame history (H >= 2) is 100%
Markov-sufficient with zero hidden sub-pixel rounding ambiguity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

IMAGE_SIZE = 64
GRID_SIZE = 8
PATCH_SIZE = IMAGE_SIZE // GRID_SIZE  # 8 pixels per VQ patch

ACTION_NOOP = 0
ACTION_LEFT = 1
ACTION_RIGHT = 2
ACTION_JUMP = 3
NUM_ACTIONS = 4
ACTION_NAMES = ("NOOP", "LEFT", "RIGHT", "JUMP")

# Arena geometry (in 64x64 pixel coordinates)
WALL_LEFT = 4
WALL_RIGHT = 60
CEILING_Y = 4
FLOOR_Y = 56
PLAYER_W = 7
PLAYER_H = 7

# One-way platforms: (x0, x1, y_top, y_bottom)
# Left mid-platform (y=42): 14px above floor -> reachable under both Standard and Low-G.
# Right high-platform (y=26): 30px above floor -> unreachable directly from floor under Standard,
# easily reachable under Low-G!
PLATFORMS: Tuple[Tuple[int, int, int, int], ...] = (
    (8, 26, 42, 45),
    (38, 56, 26, 29),
)


@dataclass(frozen=True)
class PhysicsConfig:
    name: str
    gravity: int = 2
    jump_vel: int = -9
    move_accel: int = 1
    friction: int = 1
    max_vx: int = 3
    max_vy: int = 8
    invert_controls: bool = False

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


STANDARD_PHYSICS = PhysicsConfig(
    name="standard",
    gravity=2,
    jump_vel=-9,
    move_accel=1,
    friction=1,
    max_vx=3,
    max_vy=8,
    invert_controls=False,
)

LOW_GRAVITY_PHYSICS = PhysicsConfig(
    name="low_gravity",
    gravity=1,
    jump_vel=-9,
    move_accel=1,
    friction=1,
    max_vx=3,
    max_vy=8,
    invert_controls=False,
)

# Future extension presets (tracked in EXTENSIONS.md)
ICE_FRICTION_PHYSICS = PhysicsConfig(
    name="ice_friction",
    gravity=2,
    jump_vel=-9,
    move_accel=1,
    friction=0,
    max_vx=4,
    max_vy=8,
    invert_controls=False,
)

INVERTED_CONTROLS_PHYSICS = PhysicsConfig(
    name="inverted_controls",
    gravity=2,
    jump_vel=-9,
    move_accel=1,
    friction=1,
    max_vx=3,
    max_vy=8,
    invert_controls=True,
)

PHYSICS_PRESETS: Dict[str, PhysicsConfig] = {
    "standard": STANDARD_PHYSICS,
    "low_gravity": LOW_GRAVITY_PHYSICS,
    "ice_friction": ICE_FRICTION_PHYSICS,
    "inverted_controls": INVERTED_CONTROLS_PHYSICS,
}


@dataclass
class PlatformerState:
    x: int
    y: int
    vx: int
    vy: int
    facing: int  # -1 left, +1 right
    on_ground: bool
    step_count: int = 0

    def clone(self) -> "PlatformerState":
        return PlatformerState(
            x=self.x,
            y=self.y,
            vx=self.vx,
            vy=self.vy,
            facing=self.facing,
            on_ground=self.on_ground,
            step_count=self.step_count,
        )

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _build_static_background() -> np.ndarray:
    """Pre-render the fixed 64x64 RGB arena background (identical across all physics)."""
    bg = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    # Deep indigo-slate sky
    bg[:, :] = (14, 18, 30)

    # Subtle 8x8 spatial patch guide lines (aligns visual landmarks to VQ patch grid)
    bg[::PATCH_SIZE, :] = (21, 27, 43)
    bg[:, ::PATCH_SIZE] = (21, 27, 43)

    # Ceiling bar
    bg[:CEILING_Y, :] = (40, 50, 72)
    bg[CEILING_Y - 1, :] = (72, 90, 122)

    # Left and right walls
    bg[:, :WALL_LEFT] = (40, 50, 72)
    bg[:, WALL_RIGHT:] = (40, 50, 72)
    bg[CEILING_Y:FLOOR_Y, WALL_LEFT - 1] = (72, 90, 122)
    bg[CEILING_Y:FLOOR_Y, WALL_RIGHT] = (72, 90, 122)

    # Altitude ruler tick marks every 8 pixels along inner wall edges
    for tick_y in range(8, FLOOR_Y, PATCH_SIZE):
        color = (118, 178, 214) if (tick_y // PATCH_SIZE) % 2 == 0 else (76, 114, 150)
        bg[tick_y, 1:WALL_LEFT] = color
        bg[tick_y, WALL_RIGHT : IMAGE_SIZE - 1] = color

    # Floor
    bg[FLOOR_Y:, :] = (54, 68, 92)
    bg[FLOOR_Y, :] = (128, 168, 212)  # Bright top contact edge
    bg[FLOOR_Y + 1, :] = (82, 106, 140)
    # Subtle brick seams on floor
    for bx in range(0, IMAGE_SIZE, 8):
        bg[FLOOR_Y + 2 :, bx] = (40, 52, 72)

    # Platforms
    for x0, x1, y0, y1 in PLATFORMS:
        bg[y0:y1, x0:x1] = (62, 108, 126)
        bg[y0, x0:x1] = (122, 224, 206)  # Crisp mint contact trim
        bg[y1 - 1, x0:x1] = (38, 68, 84)

    return bg


_STATIC_BG = _build_static_background()


class PlatformerEnv:
    """Deterministic 2D physics platformer with exact counterfactual cloning & region masks."""

    def __init__(
        self,
        physics: PhysicsConfig = STANDARD_PHYSICS,
        seed: int = 0,
    ) -> None:
        self.physics = physics
        self.rng = np.random.default_rng(seed)
        self.state = self._default_state()

    def _default_state(self) -> PlatformerState:
        return PlatformerState(
            x=28,
            y=FLOOR_Y - PLAYER_H,
            vx=0,
            vy=0,
            facing=1,
            on_ground=True,
            step_count=0,
        )

    def _is_supported(self, x: int, y: int) -> bool:
        bottom = y + PLAYER_H
        if bottom >= FLOOR_Y:
            return True
        for x0, x1, y0, _ in PLATFORMS:
            if bottom == y0 and (x + PLAYER_W) > x0 and x < x1:
                return True
        return False

    def reset(
        self,
        seed: Optional[int] = None,
        random_spawn: bool = False,
        state: Optional[PlatformerState] = None,
    ) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if state is not None:
            self.state = state.clone()
            return self.render()

        if not random_spawn:
            self.state = self._default_state()
            return self.render()

        # Diverse valid spawns across floor and platforms (and occasional mid-air)
        mode = int(self.rng.integers(0, 10))
        facing = -1 if int(self.rng.integers(0, 2)) == 0 else 1
        if mode < 6:
            # Floor spawn
            x = int(self.rng.integers(WALL_LEFT, WALL_RIGHT - PLAYER_W + 1))
            y = FLOOR_Y - PLAYER_H
            vx = int(self.rng.integers(-2, 3))
            vy = 0
            on_ground = True
        elif mode < 8:
            # Platform spawn
            px0, px1, py0, _ = PLATFORMS[int(self.rng.integers(0, len(PLATFORMS)))]
            x = int(self.rng.integers(px0, px1 - PLAYER_W + 1))
            y = py0 - PLAYER_H
            vx = int(self.rng.integers(-2, 3))
            vy = 0
            on_ground = True
        else:
            # Mid-air spawn (ensures full vertical space coverage for tokenizer & model)
            x = int(self.rng.integers(WALL_LEFT, WALL_RIGHT - PLAYER_W + 1))
            y = int(self.rng.integers(CEILING_Y + 4, FLOOR_Y - PLAYER_H - 4))
            vx = int(self.rng.integers(-self.physics.max_vx, self.physics.max_vx + 1))
            vy = int(self.rng.integers(-6, 5))
            on_ground = False

        self.state = PlatformerState(
            x=x,
            y=y,
            vx=vx,
            vy=vy,
            facing=facing,
            on_ground=on_ground,
            step_count=0,
        )
        return self.render()

    def set_physics(self, physics: PhysicsConfig) -> None:
        self.physics = physics

    def clone(self, physics: Optional[PhysicsConfig] = None) -> "PlatformerEnv":
        env_copy = PlatformerEnv(physics=physics or self.physics, seed=0)
        env_copy.state = self.state.clone()
        return env_copy

    def step(self, action: int) -> Tuple[np.ndarray, Dict[str, object]]:
        if not (0 <= action < NUM_ACTIONS):
            raise ValueError(f"Invalid action {action}; expected 0..{NUM_ACTIONS - 1}")

        p = self.physics
        s = self.state

        # Effective horizontal action (handles optional control inversion)
        eff_action = action
        if p.invert_controls:
            if action == ACTION_LEFT:
                eff_action = ACTION_RIGHT
            elif action == ACTION_RIGHT:
                eff_action = ACTION_LEFT

        was_on_ground = self._is_supported(s.x, s.y)
        jumped = False

        # Horizontal velocity update
        vx = s.vx
        facing = s.facing
        if eff_action == ACTION_LEFT:
            vx = max(-p.max_vx, vx - p.move_accel)
            facing = -1
        elif eff_action == ACTION_RIGHT:
            vx = min(p.max_vx, vx + p.move_accel)
            facing = 1
        elif eff_action == ACTION_NOOP and was_on_ground and p.friction > 0:
            if vx > 0:
                vx = max(0, vx - p.friction)
            elif vx < 0:
                vx = min(0, vx + p.friction)

        # Horizontal movement + wall collision
        new_x = s.x + vx
        if new_x < WALL_LEFT:
            new_x = WALL_LEFT
            vx = 0
        elif new_x + PLAYER_W > WALL_RIGHT:
            new_x = WALL_RIGHT - PLAYER_W
            vx = 0

        # Vertical velocity update
        vy = s.vy
        if eff_action == ACTION_JUMP and was_on_ground:
            vy = p.jump_vel
            jumped = True
            was_on_ground = False

        # Apply gravity if airborne OR if walked off platform support
        if not was_on_ground or not self._is_supported(new_x, s.y):
            vy = min(p.max_vy, vy + p.gravity)
        else:
            vy = 0

        old_bottom = s.y + PLAYER_H
        new_y = s.y + vy
        on_ground = False

        # Ceiling collision
        if new_y < CEILING_Y:
            new_y = CEILING_Y
            if vy < 0:
                vy = 0

        # One-way platform landing (only when moving downward across top surface)
        if vy > 0:
            new_bottom = new_y + PLAYER_H
            for px0, px1, py0, _ in PLATFORMS:
                if (new_x + PLAYER_W) > px0 and new_x < px1:
                    if old_bottom <= py0 and new_bottom >= py0:
                        new_y = py0 - PLAYER_H
                        vy = 0
                        on_ground = True
                        break

        # Floor collision
        if not on_ground and (new_y + PLAYER_H) >= FLOOR_Y:
            new_y = FLOOR_Y - PLAYER_H
            vy = 0
            on_ground = True

        # Re-verify support when stationary vertically
        if not on_ground and vy == 0 and self._is_supported(new_x, new_y):
            on_ground = True

        self.state = PlatformerState(
            x=int(new_x),
            y=int(new_y),
            vx=int(vx),
            vy=int(vy),
            facing=int(facing),
            on_ground=bool(on_ground),
            step_count=s.step_count + 1,
        )

        frame = self.render()
        info = {
            "state": self.state.to_dict(),
            "jumped": jumped,
            "physics": p.name,
        }
        return frame, info

    def render(self) -> np.ndarray:
        """Render the current 64x64 uint8 RGB frame."""
        frame = _STATIC_BG.copy()
        s = self.state
        x0, y0 = s.x, s.y
        x1, y1 = x0 + PLAYER_W, y0 + PLAYER_H

        # Outer dark border for crisp sprite silhouette
        frame[y0:y1, x0:x1] = (140, 72, 24)
        # Main vibrant amber/coral player core
        frame[y0 + 1 : y1 - 1, x0 + 1 : x1 - 1] = (248, 164, 56)
        # Bright top highlight strip (aids vertical position & velocity tracking)
        frame[y0 + 1, x0 + 1 : x1 - 1] = (255, 228, 138)
        # Directional eye (2x2 dark pixels)
        eye_x = x0 + 4 if s.facing > 0 else x0 + 1
        frame[y0 + 2 : y0 + 4, eye_x : eye_x + 2] = (20, 24, 38)

        return frame

    def get_semantic_masks(self) -> Dict[str, np.ndarray]:
        """Return 8x8 float32 semantic region masks aligned 1:1 with VQ-VAE patches."""
        pixel_masks = {
            "player": np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32),
            "floor_below_player": np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32),
            "air_above_player": np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32),
            "platforms": np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32),
            "walls": np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32),
            "floor": np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32),
        }

        s = self.state
        pixel_masks["player"][s.y : s.y + PLAYER_H, s.x : s.x + PLAYER_W] = 1.0

        # Region immediately below player (16px wide band downward to floor)
        cx0 = max(WALL_LEFT, s.x - 4)
        cx1 = min(WALL_RIGHT, s.x + PLAYER_W + 4)
        below_y0 = min(IMAGE_SIZE, s.y + PLAYER_H)
        below_y1 = min(IMAGE_SIZE, max(below_y0 + 8, FLOOR_Y + 4))
        pixel_masks["floor_below_player"][below_y0:below_y1, cx0:cx1] = 1.0

        # Region immediately above player (headroom / upward trajectory corridor)
        above_y0 = max(CEILING_Y, s.y - 20)
        above_y1 = max(CEILING_Y, s.y)
        if above_y1 > above_y0:
            pixel_masks["air_above_player"][above_y0:above_y1, cx0:cx1] = 1.0

        for px0, px1, py0, py1 in PLATFORMS:
            pixel_masks["platforms"][py0:py1, px0:px1] = 1.0

        pixel_masks["walls"][:, :WALL_LEFT] = 1.0
        pixel_masks["walls"][:, WALL_RIGHT:] = 1.0
        pixel_masks["walls"][:CEILING_Y, :] = 1.0
        pixel_masks["floor"][FLOOR_Y:, :] = 1.0

        # Downsample each 64x64 pixel mask cleanly onto the exact 8x8 VQ patch grid
        patch_masks: Dict[str, np.ndarray] = {}
        for name, pm in pixel_masks.items():
            grid = pm.reshape(GRID_SIZE, PATCH_SIZE, GRID_SIZE, PATCH_SIZE).mean(axis=(1, 3))
            # Convert to crisp patch-presence indicator (>0 means patch overlaps region)
            patch_masks[name] = (grid > 0.05).astype(np.float32)

        # Ensure player always lights up at least its center patch
        pr = min(GRID_SIZE - 1, max(0, (s.y + PLAYER_H // 2) // PATCH_SIZE))
        pc = min(GRID_SIZE - 1, max(0, (s.x + PLAYER_W // 2) // PATCH_SIZE))
        patch_masks["player"][pr, pc] = 1.0

        return patch_masks


def estimate_player_centroid(frame: np.ndarray) -> Tuple[float, float]:
    """Estimate (x, y) player center directly from any 64x64 RGB uint8 frame (for Imagination mode)."""
    # Player core is warm orange/amber: high R, medium-high G, low B
    r = frame[:, :, 0].astype(np.float32)
    g = frame[:, :, 1].astype(np.float32)
    b = frame[:, :, 2].astype(np.float32)
    score = (r > 180.0) & (g > 110.0) & (b < 110.0)
    ys, xs = np.nonzero(score)
    if len(xs) == 0:
        # Fallback to max-redness pixel
        redness = r - b
        idx = int(np.argmax(redness))
        return float(idx % IMAGE_SIZE), float(idx // IMAGE_SIZE)
    return float(xs.mean()), float(ys.mean())


def rollout_counterfactual(
    history_states: List[PlatformerState],
    action: int,
    base_physics: PhysicsConfig = STANDARD_PHYSICS,
    shifted_physics: PhysicsConfig = LOW_GRAVITY_PHYSICS,
) -> Dict[str, object]:
    """Given the latest simulator state, step both physics regimes 1 step to get exact GT frames."""
    cur = history_states[-1]
    env_base = PlatformerEnv(physics=base_physics)
    env_base.reset(state=cur)
    next_base, _ = env_base.step(action)

    env_shift = PlatformerEnv(physics=shifted_physics)
    env_shift.reset(state=cur)
    next_shift, _ = env_shift.step(action)

    return {
        "next_base_frame": next_base,
        "next_base_state": env_base.state,
        "next_shifted_frame": next_shift,
        "next_shifted_state": env_shift.state,
    }

"""Canonical 64x64 top-down Mario Kart physics environment (N64 MK64 vs. Switch MK8D).

Uses ONE shared visual renderer (road, red/white apex curbs, off-road grass, kart sprite,
and drift-charge sparks) so 100% of LoRA post-training isolates pure driving physics:
  - MK64 (1996 N64): Slippery lateral traction (wide oversteer wash-out), harsh off-road
    grass drag, weak drift grip & minimal boost.
  - MK8D (2017 Switch): High rail-like lateral grip, inward drift apex bite, charged
    mini-turbo burst on drift release, forgiving off-road recovery.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

IMAGE_SIZE = 64
GRID_SIZE = 8
PATCH_SIZE = IMAGE_SIZE // GRID_SIZE  # 8 px

KART_ACTION_GAS = 0
KART_ACTION_LEFT = 1
KART_ACTION_RIGHT = 2
KART_ACTION_DRIFT_L = 3
KART_ACTION_DRIFT_R = 4
KART_NUM_ACTIONS = 5
KART_ACTION_NAMES = ("GAS", "LEFT", "RIGHT", "DRIFT_L", "DRIFT_R")

# Track surface codes
SURF_GRASS = 0
SURF_ROAD = 1
SURF_CURB = 2
SURF_WALL = 3


@dataclass(frozen=True)
class KartPhysicsConfig:
    name: str
    title: str
    max_speed: float
    accel: float
    steer_rate: float  # radians/step during normal steering
    drift_turn_rate: float  # radians/step during drift
    lateral_grip: float  # 0..1: how fast velocity aligns with heading (N64 low, MK8D high)
    drift_grip: float  # 0..1: lateral grip while drifting
    offroad_drag: float  # speed multiplier on grass
    mini_turbo_boost: float  # extra speed burst when releasing charged drift
    mini_turbo_steps: int  # boost duration in steps
    drift_charge_needed: int  # drift steps needed to arm mini-turbo

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


# Calibrated to signature feel differences between Mario Kart 64 (1996) and MK8 Deluxe (2017)
MK64_PHYSICS = KartPhysicsConfig(
    name="mk64",
    title="Mario Kart 64 (1996 N64)",
    max_speed=3.4,
    accel=0.55,
    steer_rate=0.22,
    drift_turn_rate=0.25,
    lateral_grip=0.34,  # Classic N64 slippery oversteer & wide corner wash-out
    drift_grip=0.24,  # Drifting slides wide instead of carving on rails
    offroad_drag=0.58,  # Harsh off-road mud slowdown
    mini_turbo_boost=0.4,  # Minimal burst on simple drift release
    mini_turbo_steps=2,
    drift_charge_needed=4,
)

MK8D_PHYSICS = KartPhysicsConfig(
    name="mk8d",
    title="Mario Kart 8 Deluxe (2017 Switch)",
    max_speed=3.6,
    accel=0.65,
    steer_rate=0.28,
    drift_turn_rate=0.40,  # Snappy inward apex carving during drift!
    lateral_grip=0.84,  # High rail-like lateral traction
    drift_grip=0.76,  # Holds tight line through corners
    offroad_drag=0.80,  # Much more forgiving grass recovery
    mini_turbo_boost=1.8,  # Punchy Switch mini-turbo launch!
    mini_turbo_steps=4,
    drift_charge_needed=2,
)

KART_PHYSICS_PRESETS: Dict[str, KartPhysicsConfig] = {
    "mk64": MK64_PHYSICS,
    "mk8d": MK8D_PHYSICS,
}


@dataclass
class KartState:
    x: float
    y: float
    vx: float
    vy: float
    angle: float  # radians, 0 = +x (right), pi/2 = +y (down)
    drift_dir: int  # -1 left, 0 none, +1 right
    drift_charge: int  # 0..6
    boost_timer: int  # >0 when mini-turbo active
    step_count: int = 0

    def clone(self) -> "KartState":
        return KartState(
            x=self.x,
            y=self.y,
            vx=self.vx,
            vy=self.vy,
            angle=self.angle,
            drift_dir=self.drift_dir,
            drift_charge=self.drift_charge,
            boost_timer=self.boost_timer,
            step_count=self.step_count,
        )

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _build_track_maps() -> Tuple[np.ndarray, np.ndarray]:
    """Build deterministic 64x64 circuit surface map + crisp pixel-art background.

    Rounded stadium-hairpin circuit:
      - Outer boundary wall around border (2px)
      - Off-road emerald grass around outer corners & inner island
      - Wide slate racing asphalt loop (center at (32, 32), rounded-rect radii)
      - High-contrast red/white apex curbs lining inner & outer corner edges
      - Checkered start/finish line on bottom straightaway (x=30..33, y=46..58)
    """
    surf = np.full((IMAGE_SIZE, IMAGE_SIZE), SURF_GRASS, dtype=np.uint8)
    bg = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

    # Compute signed distance to a rounded-rectangle centerline loop
    # Centerline: rounded rect centered at (32, 32), half-extents hx=19, hy=18, corner radius r=10
    yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE].astype(np.float32)
    dx = np.abs(xx - 31.5) - 10.0
    dy = np.abs(yy - 31.5) - 9.0
    outside_d = np.sqrt(np.maximum(dx, 0.0) ** 2 + np.maximum(dy, 0.0) ** 2)
    inside_d = np.minimum(np.maximum(dx, dy), 0.0)
    sdf_center = outside_d + inside_d - 11.5  # 0 on exact centerline

    # Road width = 13px (|sdf_center| <= 6.5)
    road_mask = np.abs(sdf_center) <= 6.5
    curb_mask = (np.abs(sdf_center) > 6.5) & (np.abs(sdf_center) <= 8.2)
    wall_mask = (xx < 2) | (xx >= IMAGE_SIZE - 2) | (yy < 2) | (yy >= IMAGE_SIZE - 2)

    surf[curb_mask] = SURF_CURB
    surf[road_mask] = SURF_ROAD
    surf[wall_mask] = SURF_WALL

    # Base emerald off-road grass with subtle mowed stripes
    bg[:, :] = (24, 62, 42)
    bg[(xx.astype(int) // 4 + yy.astype(int) // 4) % 2 == 0] = (29, 72, 49)

    # Crisp red/white alternating racing curbs
    curb_checker = ((xx.astype(int) // 3 + yy.astype(int) // 3) % 2) == 0
    bg[curb_mask & curb_checker] = (206, 62, 58)
    bg[curb_mask & ~curb_checker] = (232, 236, 242)

    # Slate asphalt road
    bg[road_mask] = (48, 55, 68)
    # Subtle dashed racing centerline
    centerline = (np.abs(sdf_center) <= 0.8) & (((xx.astype(int) + yy.astype(int)) // 3) % 2 == 0)
    bg[centerline] = (78, 90, 110)

    # Subtle 8x8 VQ patch guide ticks on road/grass
    bg[::PATCH_SIZE, :] = np.clip(bg[::PATCH_SIZE, :].astype(int) + 6, 0, 255).astype(np.uint8)
    bg[:, ::PATCH_SIZE] = np.clip(bg[:, ::PATCH_SIZE].astype(int) + 6, 0, 255).astype(np.uint8)

    # Checkered start/finish strip on bottom straightaway (x=30..33, y=45..57)
    for y in range(44, 58):
        for x in range(30, 34):
            if surf[y, x] == SURF_ROAD:
                bg[y, x] = (238, 242, 248) if ((x + y) % 2 == 0) else (24, 28, 36)

    # Outer guard wall
    bg[wall_mask] = (40, 48, 64)
    bg[2, 2 : IMAGE_SIZE - 2] = (96, 114, 144)
    bg[IMAGE_SIZE - 3, 2 : IMAGE_SIZE - 2] = (96, 114, 144)
    bg[2 : IMAGE_SIZE - 2, 2] = (96, 114, 144)
    bg[2 : IMAGE_SIZE - 2, IMAGE_SIZE - 3] = (96, 114, 144)

    return surf, bg


_TRACK_SURF, _TRACK_BG = _build_track_maps()


def _wrap_angle(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


class KartEnv:
    """Deterministic top-down Mario Kart physics simulator with exact 8x8 semantic masks."""

    def __init__(
        self,
        physics: KartPhysicsConfig = MK64_PHYSICS,
        seed: int = 0,
    ) -> None:
        self.physics = physics
        self.rng = np.random.default_rng(seed)
        self.state = self._default_state()

    def _default_state(self) -> KartState:
        # Start on bottom straightaway heading right (+x) into the bottom-right corner
        return KartState(
            x=32.0,
            y=50.5,
            vx=2.6,
            vy=0.0,
            angle=0.0,
            drift_dir=0,
            drift_charge=0,
            boost_timer=0,
            step_count=0,
        )

    def reset(
        self,
        seed: Optional[int] = None,
        random_spawn: bool = False,
        state: Optional[KartState] = None,
    ) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if state is not None:
            self.state = state.clone()
            return self.render()
        if not random_spawn:
            self.state = self._default_state()
            return self.render()

        # Sample spawn along the oval circuit (counter-clockwise or clockwise) with realistic speed
        road_ys, road_xs = np.nonzero(_TRACK_SURF == SURF_ROAD)
        idx = int(self.rng.integers(0, len(road_xs)))
        x = float(road_xs[idx])
        y = float(road_ys[idx])

        # Tangent direction around center (31.5, 31.5) (counter-clockwise: +x at bottom, -y at right, -x at top, +y at left)
        rx = x - 31.5
        ry = y - 31.5
        ccw_angle = math.atan2(-rx, ry)  #Wait: at bottom (rx=0, ry=+19) -> atan2(0, 19)=0 (+x)! At right (rx=+19, ry=0) -> atan2(-19, 0)=-pi/2 (-y, up)!
        direction_sign = 1.0 if float(self.rng.random()) < 0.85 else -1.0
        angle = _wrap_angle(
            (ccw_angle if direction_sign > 0 else ccw_angle + math.pi)
            + float(self.rng.uniform(-0.35, 0.35))
        )
        speed = float(self.rng.uniform(1.4, self.physics.max_speed))
        drift_dir = int(self.rng.choice([-1, 0, 0, 0, 1]))
        drift_charge = int(self.rng.integers(0, 4)) if drift_dir != 0 else 0

        self.state = KartState(
            x=x,
            y=y,
            vx=speed * math.cos(angle),
            vy=speed * math.sin(angle),
            angle=angle,
            drift_dir=drift_dir,
            drift_charge=drift_charge,
            boost_timer=0,
            step_count=0,
        )
        return self.render()

    def set_physics(self, physics: KartPhysicsConfig) -> None:
        self.physics = physics

    def clone(self, physics: Optional[KartPhysicsConfig] = None) -> "KartEnv":
        c = KartEnv(physics=physics or self.physics, seed=0)
        c.state = self.state.clone()
        return c

    def _surface_at(self, x: float, y: float) -> int:
        ix = min(IMAGE_SIZE - 1, max(0, int(round(x))))
        iy = min(IMAGE_SIZE - 1, max(0, int(round(y))))
        return int(_TRACK_SURF[iy, ix])

    def step(self, action: int) -> Tuple[np.ndarray, Dict[str, object]]:
        if not (0 <= action < KART_NUM_ACTIONS):
            raise ValueError(f"Invalid kart action {action}")

        p = self.physics
        s = self.state
        angle = s.angle
        drift_dir = s.drift_dir
        drift_charge = s.drift_charge
        boost_timer = max(0, s.boost_timer - 1)

        drifting_now = action in (KART_ACTION_DRIFT_L, KART_ACTION_DRIFT_R)

        # Steering & drift state machine
        if action == KART_ACTION_LEFT:
            angle = _wrap_angle(angle - p.steer_rate)
        elif action == KART_ACTION_RIGHT:
            angle = _wrap_angle(angle + p.steer_rate)
        elif action == KART_ACTION_DRIFT_L:
            angle = _wrap_angle(angle - p.drift_turn_rate)
            drift_dir = -1
            drift_charge = min(6, drift_charge + 1)
        elif action == KART_ACTION_DRIFT_R:
            angle = _wrap_angle(angle + p.drift_turn_rate)
            drift_dir = 1
            drift_charge = min(6, drift_charge + 1)

        # Release drift -> trigger Mini-Turbo if charged!
        if not drifting_now and drift_dir != 0:
            if drift_charge >= p.drift_charge_needed:
                boost_timer = p.mini_turbo_steps
            drift_dir = 0
            drift_charge = 0

        # Heading unit vector
        hx = math.cos(angle)
        hy = math.sin(angle)

        # Current surface
        surf = self._surface_at(s.x, s.y)
        on_grass = surf == SURF_GRASS

        # Target speed (with off-road penalty & mini-turbo boost)
        target_speed = p.max_speed
        if boost_timer > 0:
            target_speed += p.mini_turbo_boost
        elif on_grass:
            target_speed *= p.offroad_drag

        cur_speed = math.hypot(s.vx, s.vy)
        if cur_speed < target_speed:
            new_speed = min(target_speed, cur_speed + p.accel + (0.6 if boost_timer > 0 else 0.0))
        else:
            # Smooth decel when entering off-road grass or coming off boost
            drag = p.offroad_drag if (on_grass and boost_timer == 0) else 0.90
            new_speed = max(target_speed, cur_speed * drag)

        # Blend current velocity direction with new heading according to lateral grip!
        # Low grip (MK64) -> kart slides along old momentum vector (oversteer wash-out)
        # High grip (MK8D) -> velocity snaps tightly to heading (rail carving)
        grip = p.drift_grip if drifting_now else p.lateral_grip
        if cur_speed > 1e-4:
            dir_x = (1.0 - grip) * (s.vx / cur_speed) + grip * hx
            dir_y = (1.0 - grip) * (s.vy / cur_speed) + grip * hy
            dnorm = math.hypot(dir_x, dir_y) + 1e-8
            vx = new_speed * (dir_x / dnorm)
            vy = new_speed * (dir_y / dnorm)
        else:
            vx = new_speed * hx
            vy = new_speed * hy

        new_x = s.x + vx
        new_y = s.y + vy

        # Outer wall bounce / clamp (keep kart inside [5, 58])
        if new_x < 5.0:
            new_x = 5.0
            vx = abs(vx) * 0.4
        elif new_x > 58.0:
            new_x = 58.0
            vx = -abs(vx) * 0.4
        if new_y < 5.0:
            new_y = 5.0
            vy = abs(vy) * 0.4
        elif new_y > 58.0:
            new_y = 58.0
            vy = -abs(vy) * 0.4

        self.state = KartState(
            x=float(new_x),
            y=float(new_y),
            vx=float(vx),
            vy=float(vy),
            angle=float(angle),
            drift_dir=int(drift_dir),
            drift_charge=int(drift_charge),
            boost_timer=int(boost_timer),
            step_count=s.step_count + 1,
        )
        return self.render(), {"state": self.state.to_dict(), "physics": p.name, "surface": surf}

    def render(self) -> np.ndarray:
        """Render crisp 64x64 uint8 RGB top-down frame (identical style across MK64 & MK8D)."""
        frame = _TRACK_BG.copy()
        s = self.state
        cx = int(round(s.x))
        cy = int(round(s.y))

        # Draw drift sparks / mini-turbo flame behind kart (visible state cue!)
        hx = math.cos(s.angle)
        hy = math.sin(s.angle)
        tail_x = int(round(s.x - 4.0 * hx))
        tail_y = int(round(s.y - 4.0 * hy))

        if s.boost_timer > 0:
            # Bright cyan/white mini-turbo exhaust flame
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    px, py = tail_x + dx, tail_y + dy
                    if 0 <= px < IMAGE_SIZE and 0 <= py < IMAGE_SIZE:
                        frame[py, px] = (96, 232, 255) if (abs(dx) + abs(dy) <= 2) else (44, 156, 240)
        elif s.drift_dir != 0:
            # Blue sparks early, vivid orange sparks when charged!
            spark_col = (255, 178, 48) if s.drift_charge >= 2 else (86, 176, 255)
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    px, py = tail_x + dx, tail_y + dy
                    if 0 <= px < IMAGE_SIZE and 0 <= py < IMAGE_SIZE:
                        frame[py, px] = spark_col

        # Draw 7x7 kart body with dark tire outline, vibrant crimson/amber chassis, and bright nose visor
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                px, py = cx + dx, cy + dy
                if not (0 <= px < IMAGE_SIZE and 0 <= py < IMAGE_SIZE):
                    continue
                if abs(dx) == 3 and abs(dy) == 3:
                    continue  # Rounded silhouette
                if abs(dx) == 3 or abs(dy) == 3:
                    frame[py, px] = (28, 30, 38)  # Dark tires/outline
                else:
                    frame[py, px] = (242, 132, 48)  # High-contrast racing orange/coral chassis

        # Bright white nose dot along heading so orientation is crystal clear even in 1 frame
        nx = int(round(s.x + 2.2 * hx))
        ny = int(round(s.y + 2.2 * hy))
        for dy in range(-1, 1):
            for dx in range(-1, 1):
                px, py = nx + dx, ny + dy
                if 0 <= px < IMAGE_SIZE and 0 <= py < IMAGE_SIZE:
                    frame[py, px] = (255, 248, 224)

        return frame

    def get_semantic_masks(self) -> Dict[str, np.ndarray]:
        """Return 8x8 semantic region masks aligned 1:1 with VQ-VAE patches."""
        s = self.state
        cx = int(round(s.x))
        cy = int(round(s.y))
        pr = min(GRID_SIZE - 1, max(0, cy // PATCH_SIZE))
        pc = min(GRID_SIZE - 1, max(0, cx // PATCH_SIZE))

        kart_m = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        for dy in (-3, 0, 3):
            for dx in (-3, 0, 3):
                r = min(GRID_SIZE - 1, max(0, (cy + dy) // PATCH_SIZE))
                c = min(GRID_SIZE - 1, max(0, (cx + dx) // PATCH_SIZE))
                kart_m[r, c] = 1.0
        kart_m[pr, pc] = 1.0

        # Road ahead corridor (8..18 px ahead of kart nose)
        ahead_m = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        hx, hy = math.cos(s.angle), math.sin(s.angle)
        for dist in (7.0, 12.0, 16.0):
            ax = min(IMAGE_SIZE - 1, max(0, int(round(s.x + dist * hx))))
            ay = min(IMAGE_SIZE - 1, max(0, int(round(s.y + dist * hy))))
            ahead_m[ay // PATCH_SIZE, ax // PATCH_SIZE] = 1.0

        # Surface masks downsampled cleanly onto 8x8 patch grid
        curb_px = (_TRACK_SURF == SURF_CURB).astype(np.float32)
        curb_m = (curb_px.reshape(GRID_SIZE, PATCH_SIZE, GRID_SIZE, PATCH_SIZE).mean(axis=(1, 3)) > 0.08).astype(np.float32)

        yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE]
        dist_center = np.hypot(xx - 31.5, yy - 31.5)
        outer_grass_px = ((_TRACK_SURF == SURF_GRASS) & (dist_center > 20.0)).astype(np.float32)
        inner_grass_px = ((_TRACK_SURF == SURF_GRASS) & (dist_center <= 20.0)).astype(np.float32)

        outer_m = (outer_grass_px.reshape(GRID_SIZE, PATCH_SIZE, GRID_SIZE, PATCH_SIZE).mean(axis=(1, 3)) > 0.15).astype(np.float32)
        inner_m = (inner_grass_px.reshape(GRID_SIZE, PATCH_SIZE, GRID_SIZE, PATCH_SIZE).mean(axis=(1, 3)) > 0.15).astype(np.float32)

        return {
            "player": kart_m,  # Keep canonical key names compatible with tracer/narrator
            "air_above_player": ahead_m,  # Road ahead / apex target
            "floor_below_player": curb_m,  # Apex curbs
            "platforms": inner_m,  # Inner grass island
            "walls": outer_m,  # Outer off-road grass
            "floor": curb_m,
        }


def estimate_kart_centroid(frame: np.ndarray) -> Tuple[float, float]:
    """Estimate (x, y) kart center directly from a 64x64 RGB uint8 frame."""
    r = frame[:, :, 0].astype(np.float32)
    g = frame[:, :, 1].astype(np.float32)
    b = frame[:, :, 2].astype(np.float32)
    # Kart chassis is vibrant orange (242, 132, 48): high R, medium G, low B (distinct from red curb 206,62,58)
    mask = (r > 200.0) & (g > 95.0) & (g < 195.0) & (b < 95.0)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        score = r - b
        idx = int(np.argmax(score))
        return float(idx % IMAGE_SIZE), float(idx // IMAGE_SIZE)
    return float(xs.mean()), float(ys.mean())

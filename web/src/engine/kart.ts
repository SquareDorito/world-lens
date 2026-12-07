/**
 * Exact 1:1 TypeScript port of env/kart.py (64x64 top-down Mario Kart physics: N64 MK64 vs. Switch MK8D).
 */

import { GRID_SIZE, IMAGE_SIZE, PATCH_SIZE, SemanticMasks } from "./platformer";

export const KART_ACTION_GAS = 0;
export const KART_ACTION_LEFT = 1;
export const KART_ACTION_RIGHT = 2;
export const KART_ACTION_DRIFT_L = 3;
export const KART_ACTION_DRIFT_R = 4;
export const KART_ACTION_NAMES = ["GAS", "LEFT", "RIGHT", "DRIFT_L", "DRIFT_R"] as const;

const SURF_GRASS = 0;
const SURF_ROAD = 1;
const SURF_CURB = 2;
const SURF_WALL = 3;

export interface KartPhysicsConfig {
  name: string;
  max_speed: number;
  accel: number;
  steer_rate: number;
  drift_turn_rate: number;
  lateral_grip: number;
  drift_grip: number;
  offroad_drag: number;
  mini_turbo_boost: number;
  mini_turbo_steps: number;
  drift_charge_needed: number;
}

export const MK64_PHYSICS: KartPhysicsConfig = {
  name: "mk64",
  max_speed: 3.4,
  accel: 0.55,
  steer_rate: 0.22,
  drift_turn_rate: 0.25,
  lateral_grip: 0.34,
  drift_grip: 0.24,
  offroad_drag: 0.58,
  mini_turbo_boost: 0.4,
  mini_turbo_steps: 2,
  drift_charge_needed: 4,
};

export const MK8D_PHYSICS: KartPhysicsConfig = {
  name: "mk8d",
  max_speed: 3.6,
  accel: 0.65,
  steer_rate: 0.28,
  drift_turn_rate: 0.4,
  lateral_grip: 0.84,
  drift_grip: 0.76,
  offroad_drag: 0.8,
  mini_turbo_boost: 1.8,
  mini_turbo_steps: 4,
  drift_charge_needed: 2,
};

export interface KartState {
  x: number;
  y: number;
  vx: number;
  vy: number;
  angle: number;
  drift_dir: number;
  drift_charge: number;
  boost_timer: number;
  step_count: number;
}

function wrapAngle(a: number): number {
  let r = (a + Math.PI) % (2 * Math.PI);
  if (r < 0) r += 2 * Math.PI;
  return r - Math.PI;
}

function setPixel(buf: Uint8Array, x: number, y: number, r: number, g: number, b: number) {
  if (x < 0 || x >= IMAGE_SIZE || y < 0 || y >= IMAGE_SIZE) return;
  const idx = (y * IMAGE_SIZE + x) * 3;
  buf[idx] = r;
  buf[idx + 1] = g;
  buf[idx + 2] = b;
}

function buildTrackMaps(): { surf: Uint8Array; bg: Uint8Array } {
  const surf = new Uint8Array(IMAGE_SIZE * IMAGE_SIZE);
  const bg = new Uint8Array(IMAGE_SIZE * IMAGE_SIZE * 3);

  for (let y = 0; y < IMAGE_SIZE; y++) {
    for (let x = 0; x < IMAGE_SIZE; x++) {
      const dx = Math.abs(x - 31.5) - 10.0;
      const dy = Math.abs(y - 31.5) - 9.0;
      const outD = Math.hypot(Math.max(dx, 0), Math.max(dy, 0));
      const inD = Math.min(Math.max(dx, dy), 0);
      const sdf = outD + inD - 11.5;

      const isRoad = Math.abs(sdf) <= 6.5;
      const isCurb = Math.abs(sdf) > 6.5 && Math.abs(sdf) <= 8.2;
      const isWall = x < 2 || x >= IMAGE_SIZE - 2 || y < 2 || y >= IMAGE_SIZE - 2;

      let sCode = SURF_GRASS;
      if (isCurb) sCode = SURF_CURB;
      if (isRoad) sCode = SURF_ROAD;
      if (isWall) sCode = SURF_WALL;
      surf[y * IMAGE_SIZE + x] = sCode;

      let r = 24;
      let g = 62;
      let b = 42;
      if ((Math.floor(x / 4) + Math.floor(y / 4)) % 2 === 0) {
        r = 29;
        g = 72;
        b = 49;
      }

      if (isCurb) {
        const chk = (Math.floor(x / 3) + Math.floor(y / 3)) % 2 === 0;
        [r, g, b] = chk ? [206, 62, 58] : [232, 236, 242];
      }
      if (isRoad) {
        [r, g, b] = [48, 55, 68];
        if (Math.abs(sdf) <= 0.8 && Math.floor((x + y) / 3) % 2 === 0) {
          [r, g, b] = [78, 90, 110];
        }
      }

      if (x % PATCH_SIZE === 0 || y % PATCH_SIZE === 0) {
        r = Math.min(255, r + 6);
        g = Math.min(255, g + 6);
        b = Math.min(255, b + 6);
      }

      if (isRoad && x >= 30 && x < 34 && y >= 44 && y < 58) {
        [r, g, b] = (x + y) % 2 === 0 ? [238, 242, 248] : [24, 28, 36];
      }

      if (isWall) {
        [r, g, b] = [40, 48, 64];
      } else if (x === 2 || x === IMAGE_SIZE - 3 || y === 2 || y === IMAGE_SIZE - 3) {
        [r, g, b] = [96, 114, 144];
      }

      setPixel(bg, x, y, r, g, b);
    }
  }
  return { surf, bg };
}

const { surf: TRACK_SURF, bg: TRACK_BG } = buildTrackMaps();

function emptyGrid(): number[][] {
  return Array.from({ length: GRID_SIZE }, () => new Array(GRID_SIZE).fill(0));
}

function buildStaticSurfaceMasks(): { curb: number[][]; outer: number[][]; inner: number[][] } {
  const curb = emptyGrid();
  const outer = emptyGrid();
  const inner = emptyGrid();
  for (let gr = 0; gr < GRID_SIZE; gr++) {
    for (let gc = 0; gc < GRID_SIZE; gc++) {
      let cCnt = 0;
      let oCnt = 0;
      let iCnt = 0;
      for (let dy = 0; dy < PATCH_SIZE; dy++) {
        for (let dx = 0; dx < PATCH_SIZE; dx++) {
          const y = gr * PATCH_SIZE + dy;
          const x = gc * PATCH_SIZE + dx;
          const s = TRACK_SURF[y * IMAGE_SIZE + x];
          if (s === SURF_CURB) cCnt++;
          if (s === SURF_GRASS) {
            if (Math.hypot(x - 31.5, y - 31.5) > 20.0) oCnt++;
            else iCnt++;
          }
        }
      }
      curb[gr][gc] = cCnt / 64 > 0.08 ? 1 : 0;
      outer[gr][gc] = oCnt / 64 > 0.15 ? 1 : 0;
      inner[gr][gc] = iCnt / 64 > 0.15 ? 1 : 0;
    }
  }
  return { curb, outer, inner };
}

const STATIC_SURFACE_MASKS = buildStaticSurfaceMasks();

export class BrowserKartEnv {
  physics: KartPhysicsConfig;
  state: KartState;

  constructor(physics: KartPhysicsConfig = MK64_PHYSICS) {
    this.physics = physics;
    this.state = this.defaultState();
  }

  defaultState(): KartState {
    return {
      x: 32.0,
      y: 50.5,
      vx: 2.6,
      vy: 0.0,
      angle: 0.0,
      drift_dir: 0,
      drift_charge: 0,
      boost_timer: 0,
      step_count: 0,
    };
  }

  reset(state?: KartState): Uint8Array {
    this.state = state ? { ...state } : this.defaultState();
    return this.render();
  }

  setPhysics(physics: KartPhysicsConfig): void {
    this.physics = physics;
  }

  private surfaceAt(x: number, y: number): number {
    const ix = Math.min(IMAGE_SIZE - 1, Math.max(0, Math.round(x)));
    const iy = Math.min(IMAGE_SIZE - 1, Math.max(0, Math.round(y)));
    return TRACK_SURF[iy * IMAGE_SIZE + ix];
  }

  step(action: number): Uint8Array {
    const p = this.physics;
    const s = this.state;
    let angle = s.angle;
    let driftDir = s.drift_dir;
    let driftCharge = s.drift_charge;
    let boostTimer = Math.max(0, s.boost_timer - 1);

    const driftingNow = action === KART_ACTION_DRIFT_L || action === KART_ACTION_DRIFT_R;

    if (action === KART_ACTION_LEFT) {
      angle = wrapAngle(angle - p.steer_rate);
    } else if (action === KART_ACTION_RIGHT) {
      angle = wrapAngle(angle + p.steer_rate);
    } else if (action === KART_ACTION_DRIFT_L) {
      angle = wrapAngle(angle - p.drift_turn_rate);
      driftDir = -1;
      driftCharge = Math.min(6, driftCharge + 1);
    } else if (action === KART_ACTION_DRIFT_R) {
      angle = wrapAngle(angle + p.drift_turn_rate);
      driftDir = 1;
      driftCharge = Math.min(6, driftCharge + 1);
    }

    if (!driftingNow && driftDir !== 0) {
      if (driftCharge >= p.drift_charge_needed) {
        boostTimer = p.mini_turbo_steps;
      }
      driftDir = 0;
      driftCharge = 0;
    }

    const hx = Math.cos(angle);
    const hy = Math.sin(angle);
    const onGrass = this.surfaceAt(s.x, s.y) === SURF_GRASS;

    let targetSpeed = p.max_speed;
    if (boostTimer > 0) targetSpeed += p.mini_turbo_boost;
    else if (onGrass) targetSpeed *= p.offroad_drag;

    const curSpeed = Math.hypot(s.vx, s.vy);
    let newSpeed: number;
    if (curSpeed < targetSpeed) {
      newSpeed = Math.min(targetSpeed, curSpeed + p.accel + (boostTimer > 0 ? 0.6 : 0));
    } else {
      const drag = onGrass && boostTimer === 0 ? p.offroad_drag : 0.9;
      newSpeed = Math.max(targetSpeed, curSpeed * drag);
    }

    const grip = driftingNow ? p.drift_grip : p.lateral_grip;
    let vx: number;
    let vy: number;
    if (curSpeed > 1e-4) {
      const dirX = (1 - grip) * (s.vx / curSpeed) + grip * hx;
      const dirY = (1 - grip) * (s.vy / curSpeed) + grip * hy;
      const dn = Math.hypot(dirX, dirY) + 1e-8;
      vx = newSpeed * (dirX / dn);
      vy = newSpeed * (dirY / dn);
    } else {
      vx = newSpeed * hx;
      vy = newSpeed * hy;
    }

    let newX = s.x + vx;
    let newY = s.y + vy;
    if (newX < 5) {
      newX = 5;
      vx = Math.abs(vx) * 0.4;
    } else if (newX > 58) {
      newX = 58;
      vx = -Math.abs(vx) * 0.4;
    }
    if (newY < 5) {
      newY = 5;
      vy = Math.abs(vy) * 0.4;
    } else if (newY > 58) {
      newY = 58;
      vy = -Math.abs(vy) * 0.4;
    }

    this.state = {
      x: newX,
      y: newY,
      vx,
      vy,
      angle,
      drift_dir: driftDir,
      drift_charge: driftCharge,
      boost_timer: boostTimer,
      step_count: s.step_count + 1,
    };
    return this.render();
  }

  render(): Uint8Array {
    const frame = new Uint8Array(TRACK_BG);
    const s = this.state;
    const cx = Math.round(s.x);
    const cy = Math.round(s.y);
    const hx = Math.cos(s.angle);
    const hy = Math.sin(s.angle);
    const tailX = Math.round(s.x - 4.0 * hx);
    const tailY = Math.round(s.y - 4.0 * hy);

    if (s.boost_timer > 0) {
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const [r, g, b] = Math.abs(dx) + Math.abs(dy) <= 2 ? [96, 232, 255] : [44, 156, 240];
          setPixel(frame, tailX + dx, tailY + dy, r, g, b);
        }
      }
    } else if (s.drift_dir !== 0) {
      const [r, g, b] = s.drift_charge >= 2 ? [255, 178, 48] : [86, 176, 255];
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          setPixel(frame, tailX + dx, tailY + dy, r, g, b);
        }
      }
    }

    for (let dy = -3; dy <= 3; dy++) {
      for (let dx = -3; dx <= 3; dx++) {
        if (Math.abs(dx) === 3 && Math.abs(dy) === 3) continue;
        if (Math.abs(dx) === 3 || Math.abs(dy) === 3) {
          setPixel(frame, cx + dx, cy + dy, 28, 30, 38);
        } else {
          setPixel(frame, cx + dx, cy + dy, 242, 132, 48);
        }
      }
    }

    const nx = Math.round(s.x + 2.2 * hx);
    const ny = Math.round(s.y + 2.2 * hy);
    for (let dy = -1; dy <= 0; dy++) {
      for (let dx = -1; dx <= 0; dx++) {
        setPixel(frame, nx + dx, ny + dy, 255, 248, 224);
      }
    }
    return frame;
  }

  getSemanticMasks(): SemanticMasks {
    const s = this.state;
    const cx = Math.round(s.x);
    const cy = Math.round(s.y);
    const pr = Math.min(GRID_SIZE - 1, Math.max(0, Math.floor(cy / PATCH_SIZE)));
    const pc = Math.min(GRID_SIZE - 1, Math.max(0, Math.floor(cx / PATCH_SIZE)));

    const player = emptyGrid();
    for (const dy of [-3, 0, 3]) {
      for (const dx of [-3, 0, 3]) {
        const r = Math.min(GRID_SIZE - 1, Math.max(0, Math.floor((cy + dy) / PATCH_SIZE)));
        const c = Math.min(GRID_SIZE - 1, Math.max(0, Math.floor((cx + dx) / PATCH_SIZE)));
        player[r][c] = 1;
      }
    }
    player[pr][pc] = 1;

    const ahead = emptyGrid();
    const hx = Math.cos(s.angle);
    const hy = Math.sin(s.angle);
    for (const dist of [7, 12, 16]) {
      const ax = Math.min(IMAGE_SIZE - 1, Math.max(0, Math.round(s.x + dist * hx)));
      const ay = Math.min(IMAGE_SIZE - 1, Math.max(0, Math.round(s.y + dist * hy)));
      ahead[Math.floor(ay / PATCH_SIZE)][Math.floor(ax / PATCH_SIZE)] = 1;
    }

    return {
      player,
      air_above_player: ahead,
      floor_below_player: STATIC_SURFACE_MASKS.curb,
      platforms: STATIC_SURFACE_MASKS.inner,
      walls: STATIC_SURFACE_MASKS.outer,
      floor: STATIC_SURFACE_MASKS.curb,
    };
  }
}

export function estimateKartCentroid(frameRgb: Uint8Array): [number, number] {
  let sx = 0;
  let sy = 0;
  let count = 0;
  let bestScore = -1e9;
  let bestX = 32;
  let bestY = 50;

  for (let y = 0; y < IMAGE_SIZE; y++) {
    for (let x = 0; x < IMAGE_SIZE; x++) {
      const idx = (y * IMAGE_SIZE + x) * 3;
      const r = frameRgb[idx];
      const g = frameRgb[idx + 1];
      const b = frameRgb[idx + 2];
      if (r > 200 && g > 95 && g < 195 && b < 95) {
        sx += x;
        sy += y;
        count++;
      }
      const sc = r - b;
      if (sc > bestScore) {
        bestScore = sc;
        bestX = x;
        bestY = y;
      }
    }
  }
  if (count === 0) return [bestX, bestY];
  return [sx / count, sy / count];
}

export function autoKartSemanticMasksFromFrame(frameRgb: Uint8Array): SemanticMasks {
  const [cx, cy] = estimateKartCentroid(frameRgb);
  const pr = Math.min(GRID_SIZE - 1, Math.max(0, Math.floor(cy / PATCH_SIZE)));
  const pc = Math.min(GRID_SIZE - 1, Math.max(0, Math.floor(cx / PATCH_SIZE)));
  const player = emptyGrid();
  player[pr][pc] = 1;
  return {
    player,
    air_above_player: player,
    floor_below_player: STATIC_SURFACE_MASKS.curb,
    platforms: STATIC_SURFACE_MASKS.inner,
    walls: STATIC_SURFACE_MASKS.outer,
    floor: STATIC_SURFACE_MASKS.curb,
  };
}

/**
 * Exact 1:1 TypeScript port of env/platformer.py (64x64 integer-physics 2D platformer).
 * Produces pixel-identical frames and exact 8x8 semantic region masks in the browser.
 */

export const IMAGE_SIZE = 64;
export const GRID_SIZE = 8;
export const PATCH_SIZE = 8;

export const ACTION_NOOP = 0;
export const ACTION_LEFT = 1;
export const ACTION_RIGHT = 2;
export const ACTION_JUMP = 3;
export const ACTION_NAMES = ["NOOP", "LEFT", "RIGHT", "JUMP"] as const;

const WALL_LEFT = 4;
const WALL_RIGHT = 60;
const CEILING_Y = 4;
const FLOOR_Y = 56;
const PLAYER_W = 7;
const PLAYER_H = 7;

export const PLATFORMS: readonly [number, number, number, number][] = [
  [8, 26, 42, 45],
  [38, 56, 26, 29],
];

export interface PhysicsConfig {
  name: string;
  gravity: number;
  jump_vel: number;
  move_accel: number;
  friction: number;
  max_vx: number;
  max_vy: number;
  invert_controls: boolean;
}

export const STANDARD_PHYSICS: PhysicsConfig = {
  name: "standard",
  gravity: 2,
  jump_vel: -9,
  move_accel: 1,
  friction: 1,
  max_vx: 3,
  max_vy: 8,
  invert_controls: false,
};

export const LOW_GRAVITY_PHYSICS: PhysicsConfig = {
  name: "low_gravity",
  gravity: 1,
  jump_vel: -9,
  move_accel: 1,
  friction: 1,
  max_vx: 3,
  max_vy: 8,
  invert_controls: false,
};

export interface PlatformerState {
  x: number;
  y: number;
  vx: number;
  vy: number;
  facing: number;
  on_ground: boolean;
  step_count: number;
}

export type SemanticMasks = Record<string, number[][]>;

function setPixel(buf: Uint8Array, x: number, y: number, r: number, g: number, b: number) {
  if (x < 0 || x >= IMAGE_SIZE || y < 0 || y >= IMAGE_SIZE) return;
  const idx = (y * IMAGE_SIZE + x) * 3;
  buf[idx] = r;
  buf[idx + 1] = g;
  buf[idx + 2] = b;
}

function fillRect(
  buf: Uint8Array,
  x0: number,
  x1: number,
  y0: number,
  y1: number,
  r: number,
  g: number,
  b: number
) {
  for (let y = Math.max(0, y0); y < Math.min(IMAGE_SIZE, y1); y++) {
    for (let x = Math.max(0, x0); x < Math.min(IMAGE_SIZE, x1); x++) {
      setPixel(buf, x, y, r, g, b);
    }
  }
}

function buildStaticBackground(): Uint8Array {
  const bg = new Uint8Array(IMAGE_SIZE * IMAGE_SIZE * 3);
  fillRect(bg, 0, IMAGE_SIZE, 0, IMAGE_SIZE, 14, 18, 30);

  for (let i = 0; i < IMAGE_SIZE; i += PATCH_SIZE) {
    fillRect(bg, 0, IMAGE_SIZE, i, i + 1, 21, 27, 43);
    fillRect(bg, i, i + 1, 0, IMAGE_SIZE, 21, 27, 43);
  }

  fillRect(bg, 0, IMAGE_SIZE, 0, CEILING_Y, 40, 50, 72);
  fillRect(bg, 0, IMAGE_SIZE, CEILING_Y - 1, CEILING_Y, 72, 90, 122);

  fillRect(bg, 0, WALL_LEFT, 0, IMAGE_SIZE, 40, 50, 72);
  fillRect(bg, WALL_RIGHT, IMAGE_SIZE, 0, IMAGE_SIZE, 40, 50, 72);
  fillRect(bg, WALL_LEFT - 1, WALL_LEFT, CEILING_Y, FLOOR_Y, 72, 90, 122);
  fillRect(bg, WALL_RIGHT, WALL_RIGHT + 1, CEILING_Y, FLOOR_Y, 72, 90, 122);

  for (let tickY = 8; tickY < FLOOR_Y; tickY += PATCH_SIZE) {
    const even = Math.floor(tickY / PATCH_SIZE) % 2 === 0;
    const [r, g, b] = even ? [118, 178, 214] : [76, 114, 150];
    fillRect(bg, 1, WALL_LEFT, tickY, tickY + 1, r, g, b);
    fillRect(bg, WALL_RIGHT, IMAGE_SIZE - 1, tickY, tickY + 1, r, g, b);
  }

  fillRect(bg, 0, IMAGE_SIZE, FLOOR_Y, IMAGE_SIZE, 54, 68, 92);
  fillRect(bg, 0, IMAGE_SIZE, FLOOR_Y, FLOOR_Y + 1, 128, 168, 212);
  fillRect(bg, 0, IMAGE_SIZE, FLOOR_Y + 1, FLOOR_Y + 2, 82, 106, 140);
  for (let bx = 0; bx < IMAGE_SIZE; bx += 8) {
    fillRect(bg, bx, bx + 1, FLOOR_Y + 2, IMAGE_SIZE, 40, 52, 72);
  }

  for (const [x0, x1, y0, y1] of PLATFORMS) {
    fillRect(bg, x0, x1, y0, y1, 62, 108, 126);
    fillRect(bg, x0, x1, y0, y0 + 1, 122, 224, 206);
    fillRect(bg, x0, x1, y1 - 1, y1, 38, 68, 84);
  }
  return bg;
}

const STATIC_BG = buildStaticBackground();

export class BrowserPlatformerEnv {
  physics: PhysicsConfig;
  state: PlatformerState;

  constructor(physics: PhysicsConfig = STANDARD_PHYSICS) {
    this.physics = physics;
    this.state = this.defaultState();
  }

  defaultState(): PlatformerState {
    return {
      x: 28,
      y: FLOOR_Y - PLAYER_H,
      vx: 0,
      vy: 0,
      facing: 1,
      on_ground: true,
      step_count: 0,
    };
  }

  reset(state?: PlatformerState): Uint8Array {
    this.state = state ? { ...state } : this.defaultState();
    return this.render();
  }

  setPhysics(physics: PhysicsConfig): void {
    this.physics = physics;
  }

  clone(physics?: PhysicsConfig): BrowserPlatformerEnv {
    const copy = new BrowserPlatformerEnv(physics ?? this.physics);
    copy.state = { ...this.state };
    return copy;
  }

  private isSupported(x: number, y: number): boolean {
    const bottom = y + PLAYER_H;
    if (bottom >= FLOOR_Y) return true;
    for (const [x0, x1, y0] of PLATFORMS) {
      if (bottom === y0 && x + PLAYER_W > x0 && x < x1) return true;
    }
    return false;
  }

  step(action: number): Uint8Array {
    const p = this.physics;
    const s = this.state;

    let effAction = action;
    if (p.invert_controls) {
      if (action === ACTION_LEFT) effAction = ACTION_RIGHT;
      else if (action === ACTION_RIGHT) effAction = ACTION_LEFT;
    }

    let wasOnGround = this.isSupported(s.x, s.y);
    let vx = s.vx;
    let facing = s.facing;

    if (effAction === ACTION_LEFT) {
      vx = Math.max(-p.max_vx, vx - p.move_accel);
      facing = -1;
    } else if (effAction === ACTION_RIGHT) {
      vx = Math.min(p.max_vx, vx + p.move_accel);
      facing = 1;
    } else if (effAction === ACTION_NOOP && wasOnGround && p.friction > 0) {
      if (vx > 0) vx = Math.max(0, vx - p.friction);
      else if (vx < 0) vx = Math.min(0, vx + p.friction);
    }

    let newX = s.x + vx;
    if (newX < WALL_LEFT) {
      newX = WALL_LEFT;
      vx = 0;
    } else if (newX + PLAYER_W > WALL_RIGHT) {
      newX = WALL_RIGHT - PLAYER_W;
      vx = 0;
    }

    let vy = s.vy;
    if (effAction === ACTION_JUMP && wasOnGround) {
      vy = p.jump_vel;
      wasOnGround = false;
    }

    if (!wasOnGround || !this.isSupported(newX, s.y)) {
      vy = Math.min(p.max_vy, vy + p.gravity);
    } else {
      vy = 0;
    }

    const oldBottom = s.y + PLAYER_H;
    let newY = s.y + vy;
    let onGround = false;

    if (newY < CEILING_Y) {
      newY = CEILING_Y;
      if (vy < 0) vy = 0;
    }

    if (vy > 0) {
      const newBottom = newY + PLAYER_H;
      for (const [px0, px1, py0] of PLATFORMS) {
        if (newX + PLAYER_W > px0 && newX < px1) {
          if (oldBottom <= py0 && newBottom >= py0) {
            newY = py0 - PLAYER_H;
            vy = 0;
            onGround = true;
            break;
          }
        }
      }
    }

    if (!onGround && newY + PLAYER_H >= FLOOR_Y) {
      newY = FLOOR_Y - PLAYER_H;
      vy = 0;
      onGround = true;
    }

    if (!onGround && vy === 0 && this.isSupported(newX, newY)) {
      onGround = true;
    }

    this.state = {
      x: newX,
      y: newY,
      vx,
      vy,
      facing,
      on_ground: onGround,
      step_count: s.step_count + 1,
    };

    return this.render();
  }

  render(): Uint8Array {
    const frame = new Uint8Array(STATIC_BG);
    const s = this.state;
    const x0 = s.x;
    const y0 = s.y;
    const x1 = x0 + PLAYER_W;
    const y1 = y0 + PLAYER_H;

    fillRect(frame, x0, x1, y0, y1, 140, 72, 24);
    fillRect(frame, x0 + 1, x1 - 1, y0 + 1, y1 - 1, 248, 164, 56);
    fillRect(frame, x0 + 1, x1 - 1, y0 + 1, y0 + 2, 255, 228, 138);
    const eyeX = s.facing > 0 ? x0 + 4 : x0 + 1;
    fillRect(frame, eyeX, eyeX + 2, y0 + 2, y0 + 4, 20, 24, 38);
    return frame;
  }

  getSemanticMasks(): SemanticMasks {
    const s = this.state;
    const pr = Math.min(GRID_SIZE - 1, Math.max(0, Math.floor((s.y + Math.floor(PLAYER_H / 2)) / PATCH_SIZE)));
    const pc = Math.min(GRID_SIZE - 1, Math.max(0, Math.floor((s.x + Math.floor(PLAYER_W / 2)) / PATCH_SIZE)));
    return masksFromPlayerBox(s.x, s.y, pr, pc);
  }
}

function emptyGrid(): number[][] {
  return Array.from({ length: GRID_SIZE }, () => new Array(GRID_SIZE).fill(0));
}

function masksFromPlayerBox(x: number, y: number, pr: number, pc: number): SemanticMasks {
  const player = emptyGrid();
  for (let py = y; py < y + PLAYER_H; py++) {
    for (let px = x; px < x + PLAYER_W; px++) {
      const r = Math.min(GRID_SIZE - 1, Math.max(0, Math.floor(py / PATCH_SIZE)));
      const c = Math.min(GRID_SIZE - 1, Math.max(0, Math.floor(px / PATCH_SIZE)));
      player[r][c] = 1;
    }
  }
  player[pr][pc] = 1;

  const floor_below_player = emptyGrid();
  const c0 = Math.max(0, pc - 1);
  const c1 = Math.min(GRID_SIZE, pc + 2);
  for (let r = pr + 1; r < GRID_SIZE; r++) {
    for (let c = c0; c < c1; c++) floor_below_player[r][c] = 1;
  }

  const air_above_player = emptyGrid();
  for (let r = Math.max(0, pr - 2); r < pr; r++) {
    for (let c = c0; c < c1; c++) air_above_player[r][c] = 1;
  }

  const platforms = emptyGrid();
  for (const [x0, x1, y0, y1] of PLATFORMS) {
    const r0 = Math.floor(y0 / PATCH_SIZE);
    const r1 = Math.min(GRID_SIZE, Math.ceil(y1 / PATCH_SIZE));
    const p0 = Math.floor(x0 / PATCH_SIZE);
    const p1 = Math.min(GRID_SIZE, Math.ceil(x1 / PATCH_SIZE));
    for (let r = r0; r < r1; r++) {
      for (let c = p0; c < p1; c++) platforms[r][c] = 1;
    }
  }

  const walls = emptyGrid();
  for (let i = 0; i < GRID_SIZE; i++) {
    walls[0][i] = 1;
    walls[i][0] = 1;
    walls[i][GRID_SIZE - 1] = 1;
  }

  const floor = emptyGrid();
  for (let c = 0; c < GRID_SIZE; c++) floor[GRID_SIZE - 1][c] = 1;

  return { player, floor_below_player, air_above_player, platforms, walls, floor };
}

export function estimatePlayerCentroid(frameRgb: Uint8Array): [number, number] {
  let sx = 0;
  let sy = 0;
  let count = 0;
  let bestRed = -1e9;
  let bestX = 32;
  let bestY = 48;

  for (let y = 0; y < IMAGE_SIZE; y++) {
    for (let x = 0; x < IMAGE_SIZE; x++) {
      const idx = (y * IMAGE_SIZE + x) * 3;
      const r = frameRgb[idx];
      const g = frameRgb[idx + 1];
      const b = frameRgb[idx + 2];
      if (r > 180 && g > 110 && b < 110) {
        sx += x;
        sy += y;
        count += 1;
      }
      const red = r - b;
      if (red > bestRed) {
        bestRed = red;
        bestX = x;
        bestY = y;
      }
    }
  }
  if (count === 0) return [bestX, bestY];
  return [sx / count, sy / count];
}

export function autoSemanticMasksFromFrame(frameRgb: Uint8Array): SemanticMasks {
  const [cx, cy] = estimatePlayerCentroid(frameRgb);
  const pr = Math.min(GRID_SIZE - 1, Math.max(0, Math.floor(cy / PATCH_SIZE)));
  const pc = Math.min(GRID_SIZE - 1, Math.max(0, Math.floor(cx / PATCH_SIZE)));
  return masksFromPlayerBox(Math.round(cx - 3), Math.round(cy - 3), pr, pc);
}

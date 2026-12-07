/**
 * Declarative multi-world registry for world-lens (Platformer Gravity vs. Mario Kart N64 -> Switch).
 */

export type WorldId = "platformer" | "kart";

export interface WorldActionBtn {
  action: number;
  label: string;
  keyHint: string;
  primary?: boolean;
}

export interface WorldSpec {
  id: WorldId;
  tabLabel: string;
  shortTitle: string;
  subtitle: string;
  modelPrefix: string;
  dataPrefix: string;
  defaultProbe: string;
  controlProbe: string;
  adapterName: string;
  adapterTitle: string;
  arcButtonLabel: string;
  arcActions: number[];
  alphaSnaps: Array<{ v: number; label: string }>;
  baseLabel: string;
  postLabel: string;
  kpiShiftLabel: string;
  kpiShiftTip: string;
  actions: WorldActionBtn[];
  regionLabels: Record<string, string>;
  chapters: {
    c1Kicker: string;
    c1Title: string;
    c1IntroA: string;
    c1IntroB: string;
    exp1: string;
    exp2: string;
    exp3: string;
    c2Title: string;
    c2Intro: string;
    c3Intro: string;
  };
}

export const WORLD_SPECS: Record<WorldId, WorldSpec> = {
  platformer: {
    id: "platformer",
    tabLabel: "01 · Platformer (Gravity)",
    shortTitle: "Gravity: Standard → Low-G",
    subtitle: "Standard Gravity (g = 2) vs. Low-Gravity LoRA (g = 1)",
    modelPrefix: "/models",
    dataPrefix: "/data",
    defaultProbe: "jump_center",
    controlProbe: "floor_walk_right",
    adapterName: "low_gravity",
    adapterTitle: "Low Gravity (g: 2 → 1)",
    arcButtonLabel: "Jump Arc",
    arcActions: [0, 0, 0, 0, 0],
    alphaSnaps: [
      { v: 0.0, label: "0.0 Base" },
      { v: 0.5, label: "0.5 Blend" },
      { v: 1.0, label: "1.0 LoRA" },
      { v: 1.5, label: "1.5 Extrap" },
    ],
    baseLabel: "BASE (α=0.0)",
    postLabel: "LORA",
    kpiShiftLabel: "Vertical Δy",
    kpiShiftTip:
      "Difference in estimated player vertical centroid (Post − Base) in pixels. Negative Δy means the Low-Gravity model predicts the player higher in the air.",
    actions: [
      { action: 1, label: "LEFT [A]", keyHint: "A" },
      { action: 0, label: "NOOP [S]", keyHint: "S" },
      { action: 2, label: "RIGHT [D]", keyHint: "D" },
      { action: 3, label: "JUMP [SPC]", keyHint: "SPC", primary: true },
    ],
    regionLabels: {
      player_t: "Player (frame t)",
      player_tm1: "Player (frame t−1)",
      air_above_player: "Air above player",
      floor_below_player: "Floor below player",
      platforms: "Platforms",
      walls: "Walls / ceiling",
    },
    chapters: {
      c1Kicker: "Chapter 01 · Dynamics & Post-Training",
      c1Title: "How a LoRA Adapter Rewrites Gravity",
      c1IntroA:
        "A discrete world model predicts the next game frame purely from compressed visual tokens. Each 64×64 RGB frame is tiled into an 8×8 VQ-VAE patch grid, and a 6-layer Transformer predicts all 64 next-frame patches in a single pass from 3 history frames.",
      c1IntroB:
        "We freeze the Base world model trained on Standard Gravity (g = 2) and attach a rank-8 LoRA adapter trained on Low Gravity (g = 1) using identical sprites. Drag α to interpolate continuously between Base (0.0), Low Gravity (1.0), and extrapolated ultra-low gravity (1.5).",
      exp1: "1. Play 6-Step Imagination Jump Arc",
      exp2: "2. Test Floor Invariance Control",
      exp3: "3. Extrapolate Beyond Training (α = 1.5)",
      c2Title: "Tracing Velocity & Attention Heads",
      c2Intro:
        "A single static frame never reveals whether the player is rising or falling. Attention heads must compare Frame t against Frame t−1 to compute vertical velocity v_y and route that signal into the next-frame query tokens.",
      c3Intro:
        "Because all 64 next-frame patches are predicted in parallel, Logit Lens decodes every intermediate layer h_l simultaneously—revealing the exact depth where the model flips from Base physics to the higher Low-Gravity arc.",
    },
  },
  kart: {
    id: "kart",
    tabLabel: "02 · Mario Kart (N64 → Switch)",
    shortTitle: "Mario Kart: N64 MK64 → Switch MK8D",
    subtitle: "1996 N64 Slippery Oversteer vs. 2017 Switch Rail Drift & Mini-Turbo",
    modelPrefix: "/models/kart",
    dataPrefix: "/data/kart",
    defaultProbe: "drift_br_corner",
    controlProbe: "straight_bottom",
    adapterName: "mk8d",
    adapterTitle: "N64 MK64 → Switch MK8D",
    arcButtonLabel: "Hairpin Drift",
    arcActions: [3, 3, 0, 0, 0],
    alphaSnaps: [
      { v: 0.0, label: "0.0 N64" },
      { v: 0.5, label: "0.5 Blend" },
      { v: 1.0, label: "1.0 Switch" },
      { v: 1.5, label: "1.5 Arcade" },
    ],
    baseLabel: "N64 MK64 (α=0.0)",
    postLabel: "SWITCH MK8D",
    kpiShiftLabel: "Corner Shift",
    kpiShiftTip:
      "Euclidean trajectory separation (px) between Switch MK8D and N64 MK64 predicted kart centroids. Larger separation on hairpins reflects tighter rail-carving grip & mini-turbo burst.",
    actions: [
      { action: 1, label: "LEFT [A]", keyHint: "A" },
      { action: 0, label: "GAS [W]", keyHint: "W" },
      { action: 2, label: "RIGHT [D]", keyHint: "D" },
      { action: 3, label: "DRIFT L [Q]", keyHint: "Q", primary: true },
      { action: 4, label: "DRIFT R [E]", keyHint: "E", primary: true },
    ],
    regionLabels: {
      player_t: "Kart (frame t)",
      player_tm1: "Kart (frame t−1 / slip)",
      air_above_player: "Road ahead / apex",
      floor_below_player: "Red/white apex curbs",
      platforms: "Inner grass island",
      walls: "Outer off-road grass",
    },
    chapters: {
      c1Kicker: "Chapter 01 · Console-Era Racing Physics",
      c1Title: "Mario Kart 64 (1996) vs. MK8 Deluxe (2017)",
      c1IntroA:
        "Comparing raw N64 and Switch screenshots would mostly measure graphics shaders, not physics. Instead, we project both eras onto one canonical 64×64 top-down circuit with identical road, apex curbs, kart sprites, and drift sparks—so 100% of LoRA ΔW isolates pure driving dynamics.",
      c1IntroB:
        "The frozen Base world model learns 1996 Mario Kart 64 physics (low lateral grip, wide corner wash-out, harsh off-road mud). The rank-8 LoRA adapter shifts it to 2017 Switch MK8 Deluxe (rail-carving drift grip, inward apex bite, and charged mini-turbo bursts). Scrub α to blend console generations!",
      exp1: "1. Carve Hairpin Drift (N64 Slide vs. Switch Grip)",
      exp2: "2. Test Straightaway Invariance Control",
      exp3: "3. Extrapolate Hyper-Grip Arcade Drift (α = 1.5)",
      c2Title: "Tracing Slip-Angle & Apex Attention Heads",
      c2Intro:
        "To distinguish N64 oversteer from Switch rail-carving, attention heads compare the kart's velocity vector (Frame t − Frame t−1) against its nose heading, red/white apex curbs, and drift-spark charge.",
      c3Intro:
        "Watch Logit Lens decode every intermediate layer L0 → L5 to pinpoint the exact Transformer layer that decides whether the kart washes wide like N64 or snaps onto the Switch racing line.",
    },
  },
};

/**
 * Exact TypeScript port of interp/narrator.py (DeterministicNarrator.synthesize_step_narration).
 */

import { NarrationItem } from "../types";

const REGION_LABELS: Record<string, string> = {
  player_t: "player (frame t)",
  player_tm1: "player (frame t-1 / velocity cue)",
  floor_below_player: "floor below player",
  air_above_player: "air above player",
  platforms: "platforms",
  walls: "walls",
};

export interface StepNarrationInput {
  alpha: number;
  num_changed_patches: number;
  dx_shift_px: number;
  dy_shift_px: number;
  residual_deltas: number[];
  kl_curve: number[];
  kl_max_curve: number[];
  commit_layer: number | null;
  head_shift_scores: number[][];
  region_shifts: Record<string, number>[][];
}

export function synthesizeStepNarration(
  trace: StepNarrationInput,
  actionName: string,
  regionLabels: Record<string, string> = REGION_LABELS
): NarrationItem[] {
  const {
    alpha,
    num_changed_patches,
    dx_shift_px,
    dy_shift_px,
    residual_deltas,
    kl_curve,
    kl_max_curve,
    commit_layer,
    head_shift_scores,
    region_shifts,
  } = trace;

  const items: NarrationItem[] = [];

  if (Math.abs(alpha) < 1e-3) {
    items.push({
      kind: "verdict",
      title: "Base Model Active (α = 0.00)",
      text: `On action \`${actionName}\`, LoRA scaling is α=0.00 so Base and Post-Trained outputs are bit-identical (0 diverged patches, max KL = 0.000). Move α > 0 to observe trajectory and circuit divergence.`,
      citations: [],
    });
    return items;
  }

  let peakResL = 0;
  for (let i = 1; i < residual_deltas.length; i++) {
    if (residual_deltas[i] > residual_deltas[peakResL]) peakResL = i;
  }

  if (num_changed_patches === 0) {
    const maxKl = Math.max(...kl_max_curve);
    items.push({
      kind: "verdict",
      title: "Rule Invariance Held",
      text: `On action \`${actionName}\` at α=${alpha.toFixed(2)}, all 64 spatial tokens agree with Base (0 patches diverged; max Logit-Lens KL=${maxKl.toFixed(3)}, peak ||Δh_${peakResL}||=${residual_deltas[peakResL].toFixed(3)}). LoRA leaves grounded/non-gravity dynamics intact.`,
      citations: [{ layer: peakResL }],
    });
  } else {
    const dir =
      dy_shift_px < -0.15
        ? "higher (upward)"
        : dy_shift_px > 0.15
        ? "lower (downward)"
        : "horizontally shifted";
    const dyStr = `${dy_shift_px >= 0 ? "+" : ""}${dy_shift_px.toFixed(2)}`;
    const dxStr = `${dx_shift_px >= 0 ? "+" : ""}${dx_shift_px.toFixed(2)}`;
    items.push({
      kind: "verdict",
      title: `Trajectory Diverged (${num_changed_patches} Patches)`,
      text: `On action \`${actionName}\` at α=${alpha.toFixed(2)}, ${num_changed_patches}/64 patches diverged from Base, shifting the predicted player ${Math.abs(dy_shift_px).toFixed(2)} px ${dir} (Δy=${dyStr} px, Δx=${dxStr} px).`,
      citations: [],
    });
  }

  if (commit_layer !== null) {
    const prevKl = commit_layer > 0 ? kl_max_curve[commit_layer - 1] : 0;
    const curKl = kl_max_curve[commit_layer];
    items.push({
      kind: "logit_lens",
      title: `Logit Lens Commit: Layer ${commit_layer}`,
      text: `The trajectory flip first commits at Layer ${commit_layer} (max patch KL rises from ${prevKl.toFixed(3)} → ${curKl.toFixed(3)}; ||Δh_${commit_layer}||=${residual_deltas[commit_layer].toFixed(3)}), peaking in residual divergence at Layer ${peakResL} (||Δh_${peakResL}||=${residual_deltas[peakResL].toFixed(3)}).`,
      citations: [{ layer: commit_layer }, { layer: peakResL }],
    });
  } else {
    items.push({
      kind: "logit_lens",
      title: `Peak Activation Shift: Layer ${peakResL}`,
      text: `Residual stream divergence peaks at Layer ${peakResL} (||Δh_${peakResL}||=${residual_deltas[peakResL].toFixed(3)}, mean KL=${kl_curve[peakResL].toFixed(4)}).`,
      citations: [{ layer: peakResL }],
    });
  }

  // Top 2 shifted heads
  const ranked: Array<{ score: number; l: number; h: number }> = [];
  for (let l = 0; l < head_shift_scores.length; l++) {
    for (let h = 0; h < head_shift_scores[l].length; h++) {
      ranked.push({ score: head_shift_scores[l][h], l, h });
    }
  }
  ranked.sort((a, b) => b.score - a.score);

  for (let rankI = 0; rankI < Math.min(2, ranked.length); rankI++) {
    const { score, l, h } = ranked[rankI];
    if (score < 1e-4) continue;
    const rshifts = region_shifts[l][h];
    let posReg = "player_t";
    let posVal = -1e9;
    let negReg = "player_t";
    let negVal = 1e9;
    for (const [k, v] of Object.entries(rshifts)) {
      if (v > posVal) {
        posVal = v;
        posReg = k;
      }
      if (v < negVal) {
        negVal = v;
        negReg = k;
      }
    }

    const parts: string[] = [];
    if (posVal > 0.2) parts.push(`+${posVal.toFixed(1)}% onto ${regionLabels[posReg] ?? posReg}`);
    if (negVal < -0.2) parts.push(`${negVal.toFixed(1)}% from ${regionLabels[negReg] ?? negReg}`);
    const regionPhrase =
      parts.length > 0
        ? `shifted attention ${parts.join(" and ")}`
        : "rebalanced fine-grained patch attention around the player";

    items.push({
      kind: "attention",
      title: `${rankI === 0 ? "Lead" : "Secondary"} Shifted Head: L${l}·H${h}`,
      text: `Layer ${l} Head ${h} ${regionPhrase} (total |ΔAttn| = ${score.toFixed(3)}, layer ||Δh_${l}|| = ${residual_deltas[l].toFixed(3)}).`,
      citations: [{ layer: l, head: h }],
    });
  }

  return items;
}

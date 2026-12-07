/**
 * 100% browser-native ONNX inference & mechanistic interpretability engine.
 * Runs WorldModelTransformer (B=2 Base+LoRA + Logit Lens) + VQ-VAE directly in WASM.
 */

import * as ort from "onnxruntime-web/wasm";
import {
  AdapterInfo,
  HealthResponse,
  InspectPayload,
  ProbeItem,
  StepPayload,
  WeightDiffReport,
} from "../types";
import {
  BrowserKartEnv,
  KART_ACTION_NAMES,
  KartState,
  MK64_PHYSICS,
  MK8D_PHYSICS,
  autoKartSemanticMasksFromFrame,
  estimateKartCentroid,
} from "./kart";
import { synthesizeStepNarration } from "./narrator";
import {
  ACTION_NAMES,
  BrowserPlatformerEnv,
  GRID_SIZE,
  IMAGE_SIZE,
  LOW_GRAVITY_PHYSICS,
  PlatformerState,
  STANDARD_PHYSICS,
  SemanticMasks,
  autoSemanticMasksFromFrame,
  estimatePlayerCentroid,
} from "./platformer";
import { WORLD_SPECS, WorldId } from "./worlds";

interface ProbeBundleEntry extends ProbeItem {
  cur_state: PlatformerState | KartState;
  ctx_tokens: number[][][]; // (3, 8, 8)
  ctx_actions: number[]; // (3,)
  masks_t: SemanticMasks;
  masks_tm1: SemanticMasks;
}

interface HistoryEntry {
  step_index: number;
  action: number;
  mode: "anchored" | "imagination";
  probe_id: string | null;
  hist_tokens: number[][][]; // (3, 8, 8)
  hist_actions: number[]; // (3,)
  masks_t: SemanticMasks | null;
  masks_tm1: SemanticMasks | null;
  payload: StepPayload;
  // Cached raw attention & Logit Lens tokens so patch/lens inspection is instant!
  attnQToT: Float32Array;
  attnQToTm1: Float32Array;
  lensBaseTokens: BigInt64Array;
  lensPostTokens: BigInt64Array;
}

const HISTORY_LEN = 3;
const N_LAYERS = 6;
const N_HEADS = 4;
const MAX_HISTORY = 128;

// Reusable offscreen 64x64 canvas for fast RGB Uint8Array -> PNG data URL conversion
let offCanvas: HTMLCanvasElement | null = null;
let offCtx: CanvasRenderingContext2D | null = null;
let offImgData: ImageData | null = null;

function rgbToDataUrl(rgb: Uint8Array, offset = 0): string {
  if (!offCanvas) {
    offCanvas = document.createElement("canvas");
    offCanvas.width = IMAGE_SIZE;
    offCanvas.height = IMAGE_SIZE;
    offCtx = offCanvas.getContext("2d")!;
    offImgData = offCtx.createImageData(IMAGE_SIZE, IMAGE_SIZE);
  }
  const rgba = offImgData!.data;
  for (let i = 0, p = offset; i < IMAGE_SIZE * IMAGE_SIZE; i++, p += 3) {
    const j = i * 4;
    rgba[j] = rgb[p];
    rgba[j + 1] = rgb[p + 1];
    rgba[j + 2] = rgb[p + 2];
    rgba[j + 3] = 255;
  }
  offCtx!.putImageData(offImgData!, 0, 0);
  return offCanvas.toDataURL("image/png");
}

function round(v: number, digits = 4): number {
  const m = Math.pow(10, digits);
  return Math.round(v * m) / m;
}

function make4D(l: number, h: number): number[][][][] {
  return Array.from({ length: l }, () =>
    Array.from({ length: h }, () =>
      Array.from({ length: GRID_SIZE }, () => new Array(GRID_SIZE).fill(0))
    )
  );
}

export class BrowserWorldEngine {
  readonly worldId: WorldId;
  private sessWm!: ort.InferenceSession;
  private sessEnc!: ort.InferenceSession;
  private sessDec!: ort.InferenceSession;

  weightDiff!: WeightDiffReport;
  probes: ProbeBundleEntry[] = [];

  private mode: "anchored" | "imagination" = "anchored";
  private alpha = 1.0;
  private activeProbeId: string | null = null;
  private platformerEnv = new BrowserPlatformerEnv(STANDARD_PHYSICS);
  private kartEnv = new BrowserKartEnv(MK64_PHYSICS);
  private ctxTokens: number[][][] = [];
  private ctxActions: number[] = [0, 0, 0];
  private curMasks: SemanticMasks | null = null;
  private prevMasks: SemanticMasks | null = null;
  private history: HistoryEntry[] = [];
  private stepCounter = 0;

  constructor(worldId: WorldId = "platformer") {
    this.worldId = worldId;
  }

  async init(onProgress?: (msg: string) => void): Promise<void> {
    const spec = WORLD_SPECS[this.worldId];
    ort.env.wasm.wasmPaths = "/ort/";
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;

    onProgress?.(`Loading ${spec.shortTitle} metadata...`);
    const [diffResp, probesResp] = await Promise.all([
      fetch(`${spec.dataPrefix}/weight_diff.json`),
      fetch(`${spec.dataPrefix}/probes.json`),
    ]);
    if (!diffResp.ok || !probesResp.ok) {
      throw new Error(`Assets for '${this.worldId}' are not published yet.`);
    }
    this.weightDiff = (await diffResp.json()) as WeightDiffReport;
    this.probes = (await probesResp.json()) as ProbeBundleEntry[];

    const opts: ort.InferenceSession.SessionOptions = {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    };

    onProgress?.("Loading VQ-VAE ONNX (1.6 MB)...");
    const [enc, dec] = await Promise.all([
      ort.InferenceSession.create(`${spec.modelPrefix}/vqvae_encode.onnx`, opts),
      ort.InferenceSession.create(`${spec.modelPrefix}/vqvae_decode.onnx`, opts),
    ]);
    this.sessEnc = enc;
    this.sessDec = dec;

    onProgress?.("Loading World Model + LoRA ONNX (11.8 MB)...");
    this.sessWm = await ort.InferenceSession.create(`${spec.modelPrefix}/world_model_traced.onnx`, opts);
  }

  getHealth(): HealthResponse {
    const spec = WORLD_SPECS[this.worldId];
    return {
      status: "ok",
      device: "wasm-browser",
      checkpoints_ready: true,
      active_adapter: spec.adapterName,
      model_config: {
        vocab_size: 256,
        num_actions: this.worldId === "kart" ? 5 : 4,
        history_len: HISTORY_LEN,
        grid_size: GRID_SIZE,
        n_layers: N_LAYERS,
        n_heads: N_HEADS,
        d_model: 192,
        d_ff: 768,
      },
      num_probes: this.probes.length,
    };
  }

  getAdapters(): AdapterInfo[] {
    const spec = WORLD_SPECS[this.worldId];
    return [
      {
        name: spec.adapterName,
        title: spec.adapterTitle,
        description: "Rank-8 LoRA adapter running live in your browser via ONNX Runtime Web.",
        rank: 8,
        path: `${spec.modelPrefix}/world_model_traced.onnx`,
      },
    ];
  }

  private async encodeFrame(frameRgb: Uint8Array): Promise<number[][]> {
    const tensor = new ort.Tensor("uint8", frameRgb, [1, IMAGE_SIZE, IMAGE_SIZE, 3]);
    const out = await this.sessEnc.run({ frame_rgb: tensor });
    const data = out.tokens.data as BigInt64Array;
    const grid: number[][] = [];
    for (let r = 0; r < GRID_SIZE; r++) {
      const row: number[] = [];
      for (let c = 0; c < GRID_SIZE; c++) row.push(Number(data[r * GRID_SIZE + c]));
      grid.push(row);
    }
    return grid;
  }

  private async decodeTokensBatch(tokensFlat: BigInt64Array, batchSize: number): Promise<Uint8Array> {
    const tensor = new ort.Tensor("int64", tokensFlat, [batchSize, GRID_SIZE, GRID_SIZE]);
    const out = await this.sessDec.run({ tokens: tensor });
    return out.frames_rgb.data as Uint8Array;
  }

  private async runTracedPass(
    histTokens: number[][][],
    histActions: number[],
    alpha: number,
    masksT: SemanticMasks | null,
    masksTm1: SemanticMasks | null,
    action: number,
    stepIndex: number
  ): Promise<{
    payload: StepPayload;
    postTokensGrid: number[][];
    attnQToT: Float32Array;
    attnQToTm1: Float32Array;
    lensBaseTokens: BigInt64Array;
    lensPostTokens: BigInt64Array;
  }> {
    const t0 = performance.now();

    // Build B=2 int64 inputs
    const htData = new BigInt64Array(2 * HISTORY_LEN * 64);
    for (let b = 0; b < 2; b++) {
      let off = b * HISTORY_LEN * 64;
      for (let k = 0; k < HISTORY_LEN; k++) {
        for (let r = 0; r < GRID_SIZE; r++) {
          for (let c = 0; c < GRID_SIZE; c++) {
            htData[off++] = BigInt(histTokens[k][r][c]);
          }
        }
      }
    }
    const haData = new BigInt64Array(2 * HISTORY_LEN);
    for (let b = 0; b < 2; b++) {
      for (let k = 0; k < HISTORY_LEN; k++) {
        haData[b * HISTORY_LEN + k] = BigInt(histActions[k]);
      }
    }
    const alphaData = new Float32Array([0.0, alpha]);

    const wmOut = await this.sessWm.run({
      hist_tokens: new ort.Tensor("int64", htData, [2, HISTORY_LEN, 64]),
      hist_actions: new ort.Tensor("int64", haData, [2, HISTORY_LEN]),
      alpha: new ort.Tensor("float32", alphaData, [2]),
    });

    const baseTok = wmOut.base_tokens.data as BigInt64Array;
    const postTok = wmOut.post_tokens.data as BigInt64Array;
    const resDeltasRaw = wmOut.residual_deltas.data as Float32Array;
    const klCurveRaw = wmOut.kl_curve.data as Float32Array;
    const klMaxRaw = wmOut.kl_max_curve.data as Float32Array;
    const lensBaseTok = wmOut.lens_base_tokens.data as BigInt64Array;
    const lensPostTok = wmOut.lens_post_tokens.data as BigInt64Array;
    const attnQToT = wmOut.attn_q_to_t.data as Float32Array;
    const attnQToTm1 = wmOut.attn_q_to_tm1.data as Float32Array;

    // Decode Base & Post frames together (B=2)
    const pairTok = new BigInt64Array(128);
    pairTok.set(baseTok, 0);
    pairTok.set(postTok, 64);
    const decodedPair = await this.decodeTokensBatch(pairTok, 2);
    const frameBytes = IMAGE_SIZE * IMAGE_SIZE * 3;
    const baseRgb = decodedPair.subarray(0, frameBytes);
    const postRgb = decodedPair.subarray(frameBytes, frameBytes * 2);

    const [bx, by] =
      this.worldId === "kart" ? estimateKartCentroid(baseRgb) : estimatePlayerCentroid(baseRgb);
    const [px, py] =
      this.worldId === "kart" ? estimateKartCentroid(postRgb) : estimatePlayerCentroid(postRgb);
    const dxShift = round(px - bx, 2);
    const dyShift =
      this.worldId === "kart"
        ? round(-Math.hypot(px - bx, py - by), 2)
        : round(py - by, 2);

    // Changed mask & post tokens 2D grid
    const changedMask: number[][] = [];
    const postTokensGrid: number[][] = [];
    const changedFlat = new Uint8Array(64);
    let numChanged = 0;
    for (let r = 0; r < GRID_SIZE; r++) {
      const cRow: number[] = [];
      const pRow: number[] = [];
      for (let c = 0; c < GRID_SIZE; c++) {
        const idx = r * GRID_SIZE + c;
        const diff = postTok[idx] !== baseTok[idx] ? 1 : 0;
        cRow.push(diff);
        changedFlat[idx] = diff;
        numChanged += diff;
        pRow.push(Number(postTok[idx]));
      }
      changedMask.push(cRow);
      postTokensGrid.push(pRow);
    }

    // Derive masks automatically if in Imagination mode
    let effMasksT = masksT;
    let effMasksTm1 = masksTm1;
    if (!effMasksT || !effMasksTm1) {
      const ctxPair = new BigInt64Array(128);
      for (let i = 0; i < 64; i++) {
        const r = Math.floor(i / GRID_SIZE);
        const c = i % GRID_SIZE;
        ctxPair[i] = BigInt(histTokens[HISTORY_LEN - 2][r][c]);
        ctxPair[64 + i] = BigInt(histTokens[HISTORY_LEN - 1][r][c]);
      }
      const ctxRgb = await this.decodeTokensBatch(ctxPair, 2);
      const maskFn =
        this.worldId === "kart" ? autoKartSemanticMasksFromFrame : autoSemanticMasksFromFrame;
      effMasksTm1 = effMasksTm1 ?? maskFn(ctxRgb.subarray(0, frameBytes));
      effMasksT = effMasksT ?? maskFn(ctxRgb.subarray(frameBytes, frameBytes * 2));
    }

    // Logit Lens changed counts & commit layer
    const lensChangedCounts: number[] = [];
    let commitLayer: number | null = null;
    for (let l = 0; l < N_LAYERS; l++) {
      let lChg = 0;
      let overlap = 0;
      const baseOff = l * 64;
      for (let i = 0; i < 64; i++) {
        const diff = lensPostTok[baseOff + i] !== lensBaseTok[baseOff + i];
        if (diff) {
          lChg++;
          if (changedFlat[i]) overlap++;
        }
      }
      lensChangedCounts.push(lChg);
      if (commitLayer === null && numChanged > 0 && overlap >= Math.max(1, Math.ceil(numChanged / 2))) {
        commitLayer = l;
      }
    }

    // Query weighting: focus on diverged patches (or player patches if 0 diverged)
    const qWeights = new Float32Array(64);
    let qSum = 0;
    for (let r = 0; r < GRID_SIZE; r++) {
      for (let c = 0; c < GRID_SIZE; c++) {
        const w = numChanged > 0 ? changedMask[r][c] : effMasksT.player[r][c];
        qWeights[r * GRID_SIZE + c] = w;
        qSum += w;
      }
    }
    const invQ = 1.0 / (qSum + 1e-8);
    for (let i = 0; i < 64; i++) qWeights[i] *= invQ;

    // Aggregate attention maps (L, H, 8, 8) for Base, Post, Delta on Frame t & t-1
    const attnTBase = make4D(N_LAYERS, N_HEADS);
    const attnTPost = make4D(N_LAYERS, N_HEADS);
    const attnTDelta = make4D(N_LAYERS, N_HEADS);
    const attnTm1Base = make4D(N_LAYERS, N_HEADS);
    const attnTm1Post = make4D(N_LAYERS, N_HEADS);
    const attnTm1Delta = make4D(N_LAYERS, N_HEADS);
    const headShiftScores: number[][] = Array.from({ length: N_LAYERS }, () => new Array(N_HEADS).fill(0));
    const regionShifts: Record<string, number>[][] = Array.from({ length: N_LAYERS }, () => []);

    const strideB = N_LAYERS * N_HEADS * 64 * 64;
    const strideL = N_HEADS * 64 * 64;
    const strideH = 64 * 64;

    for (let l = 0; l < N_LAYERS; l++) {
      for (let h = 0; h < N_HEADS; h++) {
        let shiftSum = 0;
        let totBase = 1e-8;
        let totPost = 1e-8;

        for (let k = 0; k < 64; k++) {
          let bT = 0;
          let pT = 0;
          let bTm1 = 0;
          let pTm1 = 0;
          for (let q = 0; q < 64; q++) {
            const wq = qWeights[q];
            if (wq === 0) continue;
            const idx0 = l * strideL + h * strideH + q * 64 + k;
            const idx1 = strideB + idx0;
            bT += wq * attnQToT[idx0];
            pT += wq * attnQToT[idx1];
            bTm1 += wq * attnQToTm1[idx0];
            pTm1 += wq * attnQToTm1[idx1];
          }
          const r = Math.floor(k / GRID_SIZE);
          const c = k % GRID_SIZE;
          const dT = pT - bT;
          const dTm1 = pTm1 - bTm1;
          attnTBase[l][h][r][c] = round(bT, 4);
          attnTPost[l][h][r][c] = round(pT, 4);
          attnTDelta[l][h][r][c] = round(dT, 4);
          attnTm1Base[l][h][r][c] = round(bTm1, 4);
          attnTm1Post[l][h][r][c] = round(pTm1, 4);
          attnTm1Delta[l][h][r][c] = round(dTm1, 4);

          shiftSum += Math.abs(dT) + Math.abs(dTm1);
          totBase += bT + bTm1;
          totPost += pT + pTm1;
        }
        headShiftScores[l][h] = round(shiftSum, 4);

        // Semantic region shifts (pp)
        const regionNames = ["player", "floor_below_player", "air_above_player", "platforms", "walls"] as const;
        const rMap: Record<string, number> = {
          player_t: 0,
          player_tm1: 0,
          floor_below_player: 0,
          air_above_player: 0,
          platforms: 0,
          walls: 0,
        };
        for (let r = 0; r < GRID_SIZE; r++) {
          for (let c = 0; c < GRID_SIZE; c++) {
            const dtNorm = attnTPost[l][h][r][c] / totPost - attnTBase[l][h][r][c] / totBase;
            const dtm1Norm = attnTm1Post[l][h][r][c] / totPost - attnTm1Base[l][h][r][c] / totBase;
            rMap.player_t += dtNorm * effMasksT.player[r][c];
            rMap.player_tm1 += dtm1Norm * effMasksTm1.player[r][c];
            for (const rn of regionNames) {
              if (rn === "player") continue;
              rMap[rn] += dtNorm * effMasksT[rn][r][c];
            }
          }
        }
        for (const key of Object.keys(rMap)) {
          rMap[key] = round(rMap[key] * 100.0, 2);
        }
        regionShifts[l].push(rMap);
      }
    }

    const residualDeltas = Array.from(resDeltasRaw).map((v) => round(v, 4));
    const klCurve = Array.from(klCurveRaw).map((v) => round(v, 5));
    const klMaxCurve = Array.from(klMaxRaw).map((v) => round(v, 4));
    const actNames = this.worldId === "kart" ? KART_ACTION_NAMES : ACTION_NAMES;
    const actionName = actNames[action] ?? actNames[0];
    const spec = WORLD_SPECS[this.worldId];

    const narration = synthesizeStepNarration(
      {
        alpha,
        num_changed_patches: numChanged,
        dx_shift_px: dxShift,
        dy_shift_px: dyShift,
        residual_deltas: residualDeltas,
        kl_curve: klCurve,
        kl_max_curve: klMaxCurve,
        commit_layer: commitLayer,
        head_shift_scores: headShiftScores,
        region_shifts: regionShifts,
      },
      actionName,
      spec.regionLabels
    );

    const payload: StepPayload = {
      type: "step",
      step_index: stepIndex,
      history_length: this.history.length + 1,
      mode: this.mode,
      adapter: spec.adapterName,
      checkpoints_ready: true,
      probe_id: this.activeProbeId,
      action,
      action_name: actionName,
      alpha: round(alpha, 3),
      latency_ms: round(performance.now() - t0, 1),
      base_frame: rgbToDataUrl(baseRgb),
      post_frame: rgbToDataUrl(postRgb),
      gt_base_frame: null,
      gt_post_frame: null,
      changed_mask_8x8: changedMask,
      num_changed_patches: numChanged,
      base_centroid: [round(bx, 2), round(by, 2)],
      post_centroid: [round(px, 2), round(py, 2)],
      dx_shift_px: dxShift,
      dy_shift_px: dyShift,
      residual_deltas: residualDeltas,
      residual_spatial_8x8: [],
      kl_curve: klCurve,
      kl_max_curve: klMaxCurve,
      lens_changed_counts: lensChangedCounts,
      commit_layer: commitLayer,
      attn_t_base: attnTBase,
      attn_t_post: attnTPost,
      attn_t_delta: attnTDelta,
      attn_tm1_base: attnTm1Base,
      attn_tm1_post: attnTm1Post,
      attn_tm1_delta: attnTm1Delta,
      head_shift_scores: headShiftScores,
      region_shifts: regionShifts,
      narration,
    };

    return {
      payload,
      postTokensGrid,
      attnQToT,
      attnQToTm1,
      lensBaseTokens: lensBaseTok,
      lensPostTokens: lensPostTok,
    };
  }

  private pushHistory(entry: HistoryEntry): void {
    this.history.push(entry);
    if (this.history.length > MAX_HISTORY) this.history.shift();
  }

  private getEntry(stepIndex?: number): HistoryEntry | null {
    if (this.history.length === 0) return null;
    if (stepIndex === undefined) return this.history[this.history.length - 1];
    for (let i = this.history.length - 1; i >= 0; i--) {
      if (this.history[i].step_index === stepIndex) return this.history[i];
    }
    return this.history[this.history.length - 1];
  }

  async loadProbe(probeId: string): Promise<{ step: StepPayload; inspect: InspectPayload }> {
    const probe = this.probes.find((p) => p.id === probeId) ?? this.probes[0];
    this.ctxTokens = probe.ctx_tokens.map((f) => f.map((r) => [...r]));
    this.ctxActions = [...probe.ctx_actions];
    if (this.worldId === "kart") {
      this.kartEnv.setPhysics(MK64_PHYSICS);
      this.kartEnv.reset(probe.cur_state as KartState);
    } else {
      this.platformerEnv.setPhysics(STANDARD_PHYSICS);
      this.platformerEnv.reset(probe.cur_state as PlatformerState);
    }
    this.curMasks = probe.masks_t;
    this.prevMasks = probe.masks_tm1;
    this.history = [];
    this.stepCounter = 0;
    this.activeProbeId = probe.id;

    const probeAction = this.ctxActions[HISTORY_LEN - 1];
    const res = await this.runTracedPass(
      this.ctxTokens,
      this.ctxActions,
      this.alpha,
      this.curMasks,
      this.prevMasks,
      probeAction,
      0
    );

    this.pushHistory({
      step_index: 0,
      action: probeAction,
      mode: this.mode,
      probe_id: probe.id,
      hist_tokens: this.ctxTokens.map((f) => f.map((r) => [...r])),
      hist_actions: [...this.ctxActions],
      masks_t: this.curMasks,
      masks_tm1: this.prevMasks,
      payload: res.payload,
      attnQToT: res.attnQToT,
      attnQToTm1: res.attnQToTm1,
      lensBaseTokens: res.lensBaseTokens,
      lensPostTokens: res.lensPostTokens,
    });
    this.stepCounter = 1;

    // Advance context by 1 step so subsequent actions continue smoothly
    let nextTok: number[][];
    if (this.mode === "anchored") {
      if (this.worldId === "kart") {
        const nextFrame = this.kartEnv.step(probeAction);
        nextTok = await this.encodeFrame(nextFrame);
        this.prevMasks = this.curMasks;
        this.curMasks = this.kartEnv.getSemanticMasks();
      } else {
        const nextFrame = this.platformerEnv.step(probeAction);
        nextTok = await this.encodeFrame(nextFrame);
        this.prevMasks = this.curMasks;
        this.curMasks = this.platformerEnv.getSemanticMasks();
      }
    } else {
      nextTok = res.postTokensGrid;
      this.prevMasks = null;
      this.curMasks = null;
    }
    this.ctxTokens = [...this.ctxTokens.slice(1), nextTok];
    this.ctxActions = [...this.ctxActions.slice(1), probeAction];

    const inspect = await this.inspect(0);
    return { step: res.payload, inspect };
  }

  async reset(): Promise<{ step: StepPayload; inspect: InspectPayload }> {
    this.history = [];
    this.stepCounter = 0;
    this.activeProbeId = null;
    let f0: Uint8Array;
    if (this.worldId === "kart") {
      this.kartEnv.setPhysics(MK64_PHYSICS);
      f0 = this.kartEnv.reset();
      this.curMasks = this.kartEnv.getSemanticMasks();
    } else {
      this.platformerEnv.setPhysics(STANDARD_PHYSICS);
      f0 = this.platformerEnv.reset();
      this.curMasks = this.platformerEnv.getSemanticMasks();
    }
    const tok0 = await this.encodeFrame(f0);
    this.ctxTokens = [
      tok0.map((r) => [...r]),
      tok0.map((r) => [...r]),
      tok0.map((r) => [...r]),
    ];
    this.ctxActions = [0, 0, 0];
    this.prevMasks = this.curMasks;
    return this.step(0);
  }

  async step(action: number): Promise<{ step: StepPayload; inspect: InspectPayload }> {
    const stepActions = [...this.ctxActions];
    stepActions[HISTORY_LEN - 1] = action;
    const stepTokens = this.ctxTokens.map((f) => f.map((r) => [...r]));
    const stepIdx = this.stepCounter;

    const res = await this.runTracedPass(
      stepTokens,
      stepActions,
      this.alpha,
      this.mode === "anchored" ? this.curMasks : null,
      this.mode === "anchored" ? this.prevMasks : null,
      action,
      stepIdx
    );

    this.pushHistory({
      step_index: stepIdx,
      action,
      mode: this.mode,
      probe_id: this.activeProbeId,
      hist_tokens: stepTokens,
      hist_actions: stepActions,
      masks_t: this.mode === "anchored" ? this.curMasks : null,
      masks_tm1: this.mode === "anchored" ? this.prevMasks : null,
      payload: res.payload,
      attnQToT: res.attnQToT,
      attnQToTm1: res.attnQToTm1,
      lensBaseTokens: res.lensBaseTokens,
      lensPostTokens: res.lensPostTokens,
    });
    this.stepCounter += 1;

    let nextTok: number[][];
    if (this.mode === "anchored") {
      if (this.worldId === "kart") {
        this.kartEnv.setPhysics(this.alpha >= 0.5 ? MK8D_PHYSICS : MK64_PHYSICS);
        const nextFrame = this.kartEnv.step(action);
        nextTok = await this.encodeFrame(nextFrame);
        this.prevMasks = this.curMasks;
        this.curMasks = this.kartEnv.getSemanticMasks();
      } else {
        this.platformerEnv.setPhysics(this.alpha >= 0.5 ? LOW_GRAVITY_PHYSICS : STANDARD_PHYSICS);
        const nextFrame = this.platformerEnv.step(action);
        nextTok = await this.encodeFrame(nextFrame);
        this.prevMasks = this.curMasks;
        this.curMasks = this.platformerEnv.getSemanticMasks();
      }
    } else {
      nextTok = res.postTokensGrid;
      this.prevMasks = null;
      this.curMasks = null;
    }

    this.ctxTokens = [...this.ctxTokens.slice(1), nextTok];
    this.ctxActions = [...stepActions.slice(1), 0];

    const inspect = await this.inspect(stepIdx);
    return { step: res.payload, inspect };
  }

  async setAlpha(
    alpha: number,
    stepIndex?: number
  ): Promise<{ step: StepPayload; inspect: InspectPayload }> {
    this.alpha = Math.min(1.5, Math.max(0.0, alpha));
    const entry = this.getEntry(stepIndex);
    if (!entry) return this.reset();

    const res = await this.runTracedPass(
      entry.hist_tokens,
      entry.hist_actions,
      this.alpha,
      entry.masks_t,
      entry.masks_tm1,
      entry.action,
      entry.step_index
    );
    res.payload.history_length = this.history.length;
    entry.payload = res.payload;
    entry.attnQToT = res.attnQToT;
    entry.attnQToTm1 = res.attnQToTm1;
    entry.lensBaseTokens = res.lensBaseTokens;
    entry.lensPostTokens = res.lensPostTokens;

    const inspect = await this.inspect(entry.step_index);
    return { step: res.payload, inspect };
  }

  setMode(mode: "anchored" | "imagination"): StepPayload | null {
    this.mode = mode;
    const entry = this.getEntry();
    if (!entry) return null;
    entry.payload = { ...entry.payload, mode };
    return entry.payload;
  }

  async scrub(stepIndex: number): Promise<{ step: StepPayload; inspect: InspectPayload } | null> {
    const entry = this.getEntry(stepIndex);
    if (!entry) return null;
    const inspect = await this.inspect(entry.step_index);
    return { step: { ...entry.payload, history_length: this.history.length }, inspect };
  }

  async inspect(stepIndex?: number, queryPatch?: [number, number]): Promise<InspectPayload> {
    const entry = this.getEntry(stepIndex);
    if (!entry) throw new Error("No step to inspect");

    // Batch decode all 6 Base + 6 Post Logit Lens frames in ONE fast 0.8ms VQ-VAE decode call!
    const batch12 = new BigInt64Array(12 * 64);
    batch12.set(entry.lensBaseTokens, 0);
    batch12.set(entry.lensPostTokens, 6 * 64);
    const decoded12 = await this.decodeTokensBatch(batch12, 12);
    const frameBytes = IMAGE_SIZE * IMAGE_SIZE * 3;

    const baseFrames: string[] = [];
    const postFrames: string[] = [];
    for (let l = 0; l < N_LAYERS; l++) {
      baseFrames.push(rgbToDataUrl(decoded12, l * frameBytes));
      postFrames.push(rgbToDataUrl(decoded12, (N_LAYERS + l) * frameBytes));
    }

    let patchAttnT: number[][][][] | null = null;
    let patchAttnTm1: number[][][][] | null = null;
    if (queryPatch) {
      const qFlat = queryPatch[0] * GRID_SIZE + queryPatch[1];
      patchAttnT = make4D(N_LAYERS, N_HEADS);
      patchAttnTm1 = make4D(N_LAYERS, N_HEADS);
      const strideB = N_LAYERS * N_HEADS * 64 * 64;
      const strideL = N_HEADS * 64 * 64;
      const strideH = 64 * 64;
      for (let l = 0; l < N_LAYERS; l++) {
        for (let h = 0; h < N_HEADS; h++) {
          const baseIdx = strideB + l * strideL + h * strideH + qFlat * 64;
          for (let k = 0; k < 64; k++) {
            const r = Math.floor(k / GRID_SIZE);
            const c = k % GRID_SIZE;
            patchAttnT[l][h][r][c] = round(entry.attnQToT[baseIdx + k], 4);
            patchAttnTm1[l][h][r][c] = round(entry.attnQToTm1[baseIdx + k], 4);
          }
        }
      }
    }

    return {
      type: "inspect",
      step_index: entry.step_index,
      alpha: entry.payload.alpha,
      commit_layer: entry.payload.commit_layer,
      kl_curve: entry.payload.kl_curve,
      kl_max_curve: entry.payload.kl_max_curve,
      lens_changed_counts: entry.payload.lens_changed_counts,
      logit_lens_base_frames: baseFrames,
      logit_lens_post_frames: postFrames,
      query_patch: queryPatch ?? null,
      patch_attn_t: patchAttnT,
      patch_attn_tm1: patchAttnTm1,
    };
  }
}

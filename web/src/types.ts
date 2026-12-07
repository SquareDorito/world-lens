export interface HealthResponse {
  status: string;
  device: string;
  checkpoints_ready: boolean;
  active_adapter: string;
  model_config: {
    vocab_size: number;
    num_actions: number;
    history_len: number;
    grid_size: number;
    n_layers: number;
    n_heads: number;
    d_model: number;
    d_ff: number;
  };
  num_probes: number;
}

export interface AdapterInfo {
  name: string;
  title: string;
  description: string;
  rank: number;
  path: string | null;
}

export interface ProbeItem {
  index: number;
  id: string;
  category: string;
  title: string;
  description: string;
  gt_dy_shift: number;
  thumbnail: string;
}

export interface Citation {
  layer: number;
  head?: number;
  module?: string;
}

export interface NarrationItem {
  kind: string;
  title: string;
  text: string;
  citations: Citation[];
}

export interface ModuleDiffEntry {
  layer: number;
  module: string;
  group: "attn" | "mlp";
  frobenius_norm: number;
  base_norm: number;
  relative_norm: number;
  effective_rank: number;
  subspace_alignment: number;
  singular_values: number[];
  rank: number;
  head_relative_norms?: number[];
}

export interface LayerDiffEntry {
  layer: number;
  relative_norm: number;
  attn_relative_norm: number;
  mlp_relative_norm: number;
  mean_effective_rank: number;
  mean_subspace_alignment: number;
  head_scores: number[];
  modules: Record<string, ModuleDiffEntry>;
}

export interface HeadDiffEntry {
  layer: number;
  head: number;
  relative_norm: number;
  q_rel: number;
  k_rel: number;
  v_rel: number;
  o_rel: number;
}

export interface WeightDiffReport {
  adapter: {
    name?: string;
    title?: string;
    description?: string;
    rank?: number;
  };
  layers: LayerDiffEntry[];
  top_modules: ModuleDiffEntry[];
  top_heads: HeadDiffEntry[];
  summary: {
    mean_relative_norm: number;
    max_layer: number;
    attn_vs_mlp_ratio: number;
    mean_effective_rank: number;
    mean_subspace_alignment: number;
  };
  patch_notes: {
    headline: string;
    bullets: NarrationItem[];
  };
}

export interface StepPayload {
  type: "step";
  step_index: number;
  history_length: number;
  mode: "anchored" | "imagination";
  adapter: string;
  checkpoints_ready: boolean;
  probe_id: string | null;
  action: number;
  action_name: string;
  alpha: number;
  latency_ms: number;
  base_frame: string;
  post_frame: string;
  gt_base_frame: string | null;
  gt_post_frame: string | null;
  changed_mask_8x8: number[][];
  num_changed_patches: number;
  base_centroid: [number, number];
  post_centroid: [number, number];
  dx_shift_px: number;
  dy_shift_px: number;
  residual_deltas: number[];
  residual_spatial_8x8: number[][][];
  kl_curve: number[];
  kl_max_curve: number[];
  lens_changed_counts: number[];
  commit_layer: number | null;
  attn_t_base: number[][][][];
  attn_t_post: number[][][][];
  attn_t_delta: number[][][][];
  attn_tm1_base: number[][][][];
  attn_tm1_post: number[][][][];
  attn_tm1_delta: number[][][][];
  head_shift_scores: number[][];
  region_shifts: Record<string, number>[][];
  narration: NarrationItem[];
}

export interface InspectPayload {
  type: "inspect";
  step_index: number;
  alpha: number;
  commit_layer: number | null;
  kl_curve: number[];
  kl_max_curve: number[];
  lens_changed_counts: number[];
  logit_lens_base_frames: string[];
  logit_lens_post_frames: string[];
  query_patch: [number, number] | null;
  patch_attn_t: number[][][][] | null;
  patch_attn_tm1: number[][][][] | null;
}

export type ViewMode = "ghost" | "split" | "diff";
export type AttnMode = "delta" | "post" | "base";
export type AttnSource = "t" | "tm1";
export interface FocusedHead {
  layer: number;
  head: number;
}

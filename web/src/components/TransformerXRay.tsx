import React from "react";
import {
  AttnMode,
  AttnSource,
  FocusedHead,
  InspectPayload,
  StepPayload,
  WeightDiffReport,
} from "../types";
import { InfoTip } from "./InfoTip";

interface TransformerXRayProps {
  step: StepPayload | null;
  inspect: InspectPayload | null;
  weightDiff: WeightDiffReport | null;
  focusedHead: FocusedHead | null;
  lockedHead: FocusedHead | null;
  attnMode: AttnMode;
  attnSource: AttnSource;
  showAttentionOverlay: boolean;
  onHoverHead: (h: FocusedHead | null) => void;
  onLockHead: (h: FocusedHead) => void;
  onAttnModeChange: (m: AttnMode) => void;
  onAttnSourceChange: (s: AttnSource) => void;
  onToggleOverlay: () => void;
  onClearPatchLock: () => void;
}

function MiniAttentionPreview({
  title,
  frameSrc,
  grid,
  attnMode,
}: {
  title: string;
  frameSrc: string;
  grid: number[][] | null;
  attnMode: AttnMode;
}) {
  let maxAbs = 1e-5;
  if (grid) {
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        maxAbs = Math.max(maxAbs, Math.abs(grid[r][c]));
      }
    }
  }

  return (
    <div className="mini-attn-card">
      <div className="mini-attn-title mono">{title}</div>
      <div className="mini-attn-box">
        <img src={frameSrc} alt={title} className="pixel-img" />
        {grid && (
          <svg className="patch-svg" viewBox="0 0 64 64" preserveAspectRatio="none">
            {Array.from({ length: 8 }).map((_, r) =>
              Array.from({ length: 8 }).map((__, c) => {
                const v = grid[r][c];
                const norm = Math.min(1, Math.abs(v) / maxAbs);
                if (norm <= 0.05) return null;
                const fill =
                  attnMode === "delta"
                    ? v >= 0
                      ? `rgba(45, 106, 79, ${(norm * 0.72).toFixed(3)})`
                      : `rgba(166, 58, 58, ${(norm * 0.72).toFixed(3)})`
                    : `rgba(43, 76, 126, ${(norm * 0.72).toFixed(3)})`;
                return <rect key={`${r}-${c}`} x={c * 8} y={r * 8} width={8} height={8} fill={fill} />;
              })
            )}
          </svg>
        )}
      </div>
    </div>
  );
}

export const TransformerXRay: React.FC<TransformerXRayProps> = ({
  step,
  inspect,
  weightDiff,
  focusedHead,
  lockedHead,
  attnMode,
  attnSource,
  showAttentionOverlay,
  onHoverHead,
  onLockHead,
  onAttnModeChange,
  onAttnSourceChange,
  onToggleOverlay,
  onClearPatchLock,
}) => {
  const nLayers = step?.residual_deltas.length ?? weightDiff?.layers.length ?? 6;
  const maxWeightNorm = Math.max(
    1e-5,
    ...(weightDiff?.layers.map((l) => l.relative_norm) ?? [1])
  );
  const maxResDelta = Math.max(1e-5, ...(step?.residual_deltas ?? [1]));
  const maxHeadShift = Math.max(1e-5, ...(step?.head_shift_scores.flat() ?? [1]));

  const topStaticHeads = new Set(
    (weightDiff?.top_heads ?? []).slice(0, 4).map((h) => `${h.layer}-${h.head}`)
  );

  // Extract both Frame t and Frame t-1 grids for the currently focused head so user sees both inline
  const gridT =
    step && focusedHead
      ? (attnMode === "delta"
          ? step.attn_t_delta
          : attnMode === "post"
          ? step.attn_t_post
          : step.attn_t_base)[focusedHead.layer]?.[focusedHead.head] ?? null
      : null;
  const gridTm1 =
    step && focusedHead
      ? (attnMode === "delta"
          ? step.attn_tm1_delta
          : attnMode === "post"
          ? step.attn_tm1_post
          : step.attn_tm1_base)[focusedHead.layer]?.[focusedHead.head] ?? null
      : null;

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <div className="panel-kicker mono">Interactive · 6-Layer × 4-Head Matrix</div>
          <h3 className="panel-title serif">
            Layer Weights &amp; Live Attention Heads{" "}
            <InfoTip body="Each row is one Transformer layer (L0 input → L5 output). Hover any head cell to preview its spatial attention heatmap live; click to lock focus. An amber corner pip marks the top 4 statically weight-modified heads." />
          </h3>
        </div>
        <button
          className={`btn ${showAttentionOverlay ? "active" : ""}`}
          onClick={onToggleOverlay}
        >
          Viewport Overlay: {showAttentionOverlay ? "ON" : "OFF"}
        </button>
      </div>

      {/* Attention Overlay Controls */}
      <div className="xray-controls">
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <div className="seg-group">
            <button
              className={`btn ${attnMode === "delta" ? "active" : ""}`}
              onClick={() => onAttnModeChange("delta")}
            >
              ΔAttn
            </button>
            <button
              className={`btn ${attnMode === "post" ? "active" : ""}`}
              onClick={() => onAttnModeChange("post")}
            >
              Post
            </button>
            <button
              className={`btn ${attnMode === "base" ? "active" : ""}`}
              onClick={() => onAttnModeChange("base")}
            >
              Base
            </button>
          </div>
          <InfoTip
            align="left"
            body="ΔAttn highlights Post − Base attention shifts (sage green = gained attention after LoRA, crimson = lost attention). Post and Base show raw attention probability heatmaps in indigo."
          />
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <div className="seg-group">
            <button
              className={`btn ${attnSource === "t" ? "active" : ""}`}
              onClick={() => onAttnSourceChange("t")}
            >
              Frame t
            </button>
            <button
              className={`btn ${attnSource === "tm1" ? "active" : ""}`}
              onClick={() => onAttnSourceChange("tm1")}
            >
              Frame t−1
            </button>
          </div>
          <InfoTip
            align="right"
            body="Choose whether the main viewport overlay projects attention directed onto the current frame (t) or the previous frame (t−1). Heads attending to Frame t−1 compute player velocity!"
          />
        </div>

        {inspect?.query_patch && (
          <button className="btn" onClick={onClearPatchLock}>
            Unlock Patch ({inspect.query_patch[0]},{inspect.query_patch[1]})
          </button>
        )}
      </div>

      {/* Layer Stack + 6x4 Head Matrix */}
      <table className="layer-table">
        <thead>
          <tr>
            <th style={{ width: 78 }}>Layer</th>
            <th style={{ width: 96 }}>
              ‖ΔW‖/‖W₀‖{" "}
              <InfoTip
                align="left"
                body="Static relative Frobenius norm of the LoRA weight update across this layer's Q/K/V/O and MLP matrices."
              />
            </th>
            <th style={{ width: 96 }}>
              ‖Δh_l‖₂{" "}
              <InfoTip body="Live L2 residual stream divergence between Post-Trained and Base at Layer l on the current step." />
            </th>
            <th style={{ width: 68 }}>
              KL{" "}
              <InfoTip body="Maximum patch-level KL divergence D_KL(p_l^post || p_l^base) from Logit Lens at Layer l." />
            </th>
            <th>
              Attention Heads{" "}
              <InfoTip
                align="right"
                body="Cell shading reflects live |ΔAttn| on the current step. Amber corner dot indicates a top-4 statically modified head in weight space."
              />
            </th>
          </tr>
        </thead>
        <tbody>
          {Array.from({ length: nLayers }).map((_, l) => {
            const wRel = weightDiff?.layers[l]?.relative_norm ?? 0;
            const resD = step?.residual_deltas[l] ?? 0;
            const klVal = step?.kl_max_curve[l] ?? 0;
            const isCommit = step?.commit_layer === l;

            return (
              <tr key={l} className={`layer-row ${isCommit ? "commit-row" : ""}`}>
                <td className="mono" style={{ fontSize: 12, fontWeight: 600 }}>
                  L{l}
                  {isCommit && <span className="commit-tag">Commit</span>}
                </td>
                <td>
                  <div className="bar-well">
                    <div
                      className="bar-fill"
                      style={{ width: `${Math.min(100, (wRel / maxWeightNorm) * 100)}%` }}
                    />
                  </div>
                  <div className="mono" style={{ fontSize: 10, color: "var(--ink-muted)", marginTop: 2 }}>
                    {(wRel * 100).toFixed(1)}%
                  </div>
                </td>
                <td>
                  <div className="bar-well">
                    <div
                      className="bar-fill res-fill"
                      style={{ width: `${Math.min(100, (resD / maxResDelta) * 100)}%` }}
                    />
                  </div>
                  <div className="mono" style={{ fontSize: 10, color: "var(--ink-muted)", marginTop: 2 }}>
                    {resD.toFixed(2)}
                  </div>
                </td>
                <td className="mono" style={{ fontSize: 11 }}>
                  {klVal.toFixed(2)}
                </td>
                <td>
                  <div className="head-grid">
                    {[0, 1, 2, 3].map((h) => {
                      const shift = step?.head_shift_scores[l]?.[h] ?? 0;
                      const intensity = Math.min(1, shift / maxHeadShift);
                      const isFocused = focusedHead?.layer === l && focusedHead?.head === h;
                      const isLocked = lockedHead?.layer === l && lockedHead?.head === h;
                      const isTopStatic = topStaticHeads.has(`${l}-${h}`);

                      return (
                        <button
                          key={h}
                          type="button"
                          className={`head-cell ${isFocused || isLocked ? "focused" : ""}`}
                          style={{
                            background:
                              intensity > 0.05
                                ? `color-mix(in srgb, var(--accent) ${Math.round(intensity * 32)}%, var(--surface))`
                                : "var(--surface)",
                          }}
                          onMouseEnter={() => onHoverHead({ layer: l, head: h })}
                          onMouseLeave={() => onHoverHead(null)}
                          onClick={() => onLockHead({ layer: l, head: h })}
                          title={`L${l}·H${h} | live |ΔAttn|=${shift.toFixed(3)} | static ΔW=${((weightDiff?.layers[l]?.head_scores[h] ?? 0) * 100).toFixed(1)}%`}
                        >
                          H{h}
                          {isTopStatic && <span className="head-weight-pip" />}
                        </button>
                      );
                    })}
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>

      {/* Inline Dual Spatial Attention Preview for Focused Head (Frame t & Frame t-1 side-by-side!) */}
      {step && focusedHead && (
        <div className="inline-attn-strip">
          <div className="inline-attn-header">
            <span className="mono" style={{ fontSize: 11, fontWeight: 600 }}>
              Focused Head Preview: L{focusedHead.layer}·H{focusedHead.head} (
              {attnMode === "delta" ? "ΔAttn: Sage + / Crimson −" : `${attnMode} attention`})
            </span>
            <span className="mono" style={{ fontSize: 10, color: "var(--ink-muted)" }}>
              live |ΔAttn| ={" "}
              {(step.head_shift_scores[focusedHead.layer]?.[focusedHead.head] ?? 0).toFixed(3)}
            </span>
          </div>
          <div className="mini-attn-grid">
            <MiniAttentionPreview
              title="Attention on Frame t (Current)"
              frameSrc={step.post_frame}
              grid={gridT}
              attnMode={attnMode}
            />
            <MiniAttentionPreview
              title="Attention on Frame t−1 (Velocity Cue)"
              frameSrc={step.post_frame}
              grid={gridTm1}
              attnMode={attnMode}
            />
          </div>
        </div>
      )}
    </div>
  );
};

import React, { useState } from "react";
import {
  AttnMode,
  AttnSource,
  FocusedHead,
  InspectPayload,
  StepPayload,
  WeightDiffReport,
} from "../types";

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
  const [lensView, setLensView] = useState<"post" | "base">("post");

  const nLayers = step?.residual_deltas.length ?? weightDiff?.layers.length ?? 6;
  const maxWeightNorm = Math.max(
    1e-5,
    ...(weightDiff?.layers.map((l) => l.relative_norm) ?? [1])
  );
  const maxResDelta = Math.max(1e-5, ...(step?.residual_deltas ?? [1]));
  const maxHeadShift = Math.max(
    1e-5,
    ...(step?.head_shift_scores.flat() ?? [1])
  );

  // Top 4 static weight-modified heads get a subtle amber corner pip
  const topStaticHeads = new Set(
    (weightDiff?.top_heads ?? []).slice(0, 4).map((h) => `${h.layer}-${h.head}`)
  );

  return (
    <section className="panel">
      <div className="panel-header">
        <div>
          <div className="panel-kicker mono">02 · Transformer Layer &amp; Attention X-Ray</div>
          <h2 className="panel-title serif">Weights, Activations &amp; Logit Lens</h2>
        </div>
        <button
          className={`btn ${showAttentionOverlay ? "active" : ""}`}
          onClick={onToggleOverlay}
        >
          Overlay: {showAttentionOverlay ? "ON" : "OFF"}
        </button>
      </div>

      {/* Attention Overlay Controls */}
      <div className="xray-controls">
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
        <div className="seg-group">
          <button
            className={`btn ${attnSource === "t" ? "active" : ""}`}
            onClick={() => onAttnSourceChange("t")}
            title="Attention directed onto current frame t"
          >
            Frame t
          </button>
          <button
            className={`btn ${attnSource === "tm1" ? "active" : ""}`}
            onClick={() => onAttnSourceChange("tm1")}
            title="Attention directed onto previous frame t-1 (velocity cue)"
          >
            Frame t−1
          </button>
        </div>
        {inspect?.query_patch && (
          <button className="btn" onClick={onClearPatchLock}>
            Unlock ({inspect.query_patch[0]},{inspect.query_patch[1]})
          </button>
        )}
      </div>

      {/* Layer Stack + 6x4 Head Matrix */}
      <table className="layer-table">
        <thead>
          <tr>
            <th style={{ width: 76 }}>Layer</th>
            <th style={{ width: 92 }}>‖ΔW‖/‖W₀‖</th>
            <th style={{ width: 92 }}>‖Δh_l‖₂</th>
            <th style={{ width: 64 }}>KL</th>
            <th>Attention Heads (Hover / Click)</th>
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
                  <div className="bar-well" title={`Static weight shift: ${(wRel * 100).toFixed(2)}%`}>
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
                  <div className="bar-well" title={`Live residual delta norm: ${resD.toFixed(3)}`}>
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
                      const isFocused =
                        focusedHead?.layer === l && focusedHead?.head === h;
                      const isLocked =
                        lockedHead?.layer === l && lockedHead?.head === h;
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

      {/* Logit Lens Layer Strip */}
      <div className="section-subhead">
        <h3 className="serif">Logit Lens Trajectory Decode (L0 → L5)</h3>
        <div className="seg-group">
          <button
            className={`btn ${lensView === "post" ? "active" : ""}`}
            onClick={() => setLensView("post")}
          >
            LoRA (α={step?.alpha.toFixed(2) ?? "1.00"})
          </button>
          <button
            className={`btn ${lensView === "base" ? "active" : ""}`}
            onClick={() => setLensView("base")}
          >
            Base (α=0.0)
          </button>
        </div>
      </div>

      <div className="lens-strip">
        {Array.from({ length: nLayers }).map((_, l) => {
          const imgSrc =
            lensView === "post"
              ? inspect?.logit_lens_post_frames[l]
              : inspect?.logit_lens_base_frames[l];
          const isCommit = step?.commit_layer === l;
          const chg = step?.lens_changed_counts[l] ?? 0;

          return (
            <div
              key={l}
              className={`lens-card ${isCommit ? "commit-card" : ""}`}
              onClick={() => onLockHead({ layer: l, head: focusedHead?.head ?? 0 })}
              title={`Layer ${l} Logit Lens (${chg} diverged patches, max KL=${(step?.kl_max_curve[l] ?? 0).toFixed(3)})`}
            >
              {imgSrc ? (
                <img src={imgSrc} alt={`Layer ${l} decode`} className="lens-card-img" />
              ) : (
                <div className="lens-card-img" />
              )}
              <div className="lens-meta mono">
                <strong>L{l}</strong>
                <span>{chg}Δ</span>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
};

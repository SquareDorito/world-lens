import React, { useEffect, useRef } from "react";
import {
  AttnMode,
  AttnSource,
  FocusedHead,
  InspectPayload,
  ProbeItem,
  StepPayload,
  ViewMode,
} from "../types";
import { InfoTip } from "./InfoTip";

interface WorldViewportProps {
  step: StepPayload | null;
  inspect: InspectPayload | null;
  probes: ProbeItem[];
  alpha: number;
  viewMode: ViewMode;
  attnMode: AttnMode;
  attnSource: AttnSource;
  showAttentionOverlay: boolean;
  focusedHead: FocusedHead | null;
  hoveredPatch: [number, number] | null;
  onAlphaChange: (alpha: number) => void;
  onViewModeChange: (m: ViewMode) => void;
  onModeChange: (m: "anchored" | "imagination") => void;
  onStepAction: (action: number) => void;
  onLoadProbe: (probeId: string) => void;
  onReset: () => void;
  onScrub: (stepIndex: number) => void;
  onHoverPatch: (patch: [number, number] | null) => void;
  onClickPatch: (patch: [number, number]) => void;
  onRunJumpArc: () => void;
}

function PixelDiffCanvas({ baseSrc, postSrc }: { baseSrc: string; postSrc: string }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const imgA = new Image();
    const imgB = new Image();
    let loaded = 0;

    const draw = () => {
      loaded += 1;
      if (loaded < 2) return;
      const offA = document.createElement("canvas");
      const offB = document.createElement("canvas");
      offA.width = offB.width = 64;
      offA.height = offB.height = 64;
      const cA = offA.getContext("2d")!;
      const cB = offB.getContext("2d")!;
      cA.drawImage(imgA, 0, 0);
      cB.drawImage(imgB, 0, 0);
      const dA = cA.getImageData(0, 0, 64, 64).data;
      const dB = cB.getImageData(0, 0, 64, 64).data;
      const out = ctx.createImageData(64, 64);

      for (let i = 0; i < dA.length; i += 4) {
        const diff =
          (Math.abs(dB[i] - dA[i]) +
            Math.abs(dB[i + 1] - dA[i + 1]) +
            Math.abs(dB[i + 2] - dA[i + 2])) /
          3;
        const amp = Math.min(255, diff * 2.4);
        const lum = (dB[i] * 0.299 + dB[i + 1] * 0.587 + dB[i + 2] * 0.114) * 0.35;
        out.data[i] = Math.min(255, lum + amp);
        out.data[i + 1] = Math.min(255, lum + amp * 0.32);
        out.data[i + 2] = Math.min(255, lum + amp * 0.12);
        out.data[i + 3] = 255;
      }
      ctx.putImageData(out, 0, 0);
    };

    imgA.onload = draw;
    imgB.onload = draw;
    imgA.src = baseSrc;
    imgB.src = postSrc;
  }, [baseSrc, postSrc]);

  return <canvas ref={canvasRef} width={64} height={64} className="pixel-canvas" />;
}

export const WorldViewport: React.FC<WorldViewportProps> = ({
  step,
  inspect,
  probes,
  alpha,
  viewMode,
  attnMode,
  attnSource,
  showAttentionOverlay,
  focusedHead,
  hoveredPatch,
  onAlphaChange,
  onViewModeChange,
  onModeChange,
  onStepAction,
  onLoadProbe,
  onReset,
  onScrub,
  onHoverPatch,
  onClickPatch,
  onRunJumpArc,
}) => {
  let attnGrid: number[][] | null = null;
  if (step && showAttentionOverlay && focusedHead) {
    const { layer, head } = focusedHead;
    const usePatchSpecific =
      inspect &&
      inspect.query_patch !== null &&
      inspect.step_index === step.step_index &&
      ((attnSource === "t" && inspect.patch_attn_t) ||
        (attnSource === "tm1" && inspect.patch_attn_tm1));

    if (usePatchSpecific && attnMode !== "base") {
      const src = attnSource === "t" ? inspect!.patch_attn_t! : inspect!.patch_attn_tm1!;
      attnGrid = src[layer]?.[head] ?? null;
    } else if (attnSource === "t") {
      const map =
        attnMode === "delta"
          ? step.attn_t_delta
          : attnMode === "post"
          ? step.attn_t_post
          : step.attn_t_base;
      attnGrid = map[layer]?.[head] ?? null;
    } else {
      const map =
        attnMode === "delta"
          ? step.attn_tm1_delta
          : attnMode === "post"
          ? step.attn_tm1_post
          : step.attn_tm1_base;
      attnGrid = map[layer]?.[head] ?? null;
    }
  }

  let maxAbsAttn = 1e-5;
  if (attnGrid) {
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        maxAbsAttn = Math.max(maxAbsAttn, Math.abs(attnGrid[r][c]));
      }
    }
  }

  const groupedProbes = probes.reduce<Record<string, ProbeItem[]>>((acc, p) => {
    (acc[p.category] ||= []).push(p);
    return acc;
  }, {});

  const dyClass =
    step && step.dy_shift_px < -0.15
      ? "dir-pos"
      : step && step.dy_shift_px > 0.15
      ? "dir-neg"
      : "";

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <div className="panel-kicker mono">Interactive · Live World Viewport</div>
          <h3 className="panel-title serif">
            Base vs. Post-Trained Rollout{" "}
            <InfoTip body="Each step runs a single batched B=2 forward pass: sample 0 uses the frozen Base weights (α=0) and sample 1 uses W₀ + α·ΔW. Both predictions are decoded through the same frozen 8×8 EMA VQ-VAE." />
          </h3>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <div className="seg-group">
            <button
              className={`btn ${step?.mode === "anchored" ? "active" : ""}`}
              onClick={() => onModeChange("anchored")}
            >
              Anchored
            </button>
            <button
              className={`btn ${step?.mode === "imagination" ? "active" : ""}`}
              onClick={() => onModeChange("imagination")}
            >
              Imagination
            </button>
          </div>
          <InfoTip
            align="right"
            body="Anchored Mode steps the true deterministic simulator and compares 1-step counterfactual predictions with zero drift. Imagination Mode feeds the world model's own predicted tokens back as input for closed-loop multi-step dreaming."
          />
        </div>
      </div>

      {/* Probe selector & Jump Arc */}
      <div className="probe-row">
        <select
          className="select-input"
          value={step?.probe_id ?? ""}
          onChange={(e) => {
            if (e.target.value) onLoadProbe(e.target.value);
          }}
        >
          <option value="">-- Select Counterfactual Probe (24) --</option>
          {Object.entries(groupedProbes).map(([cat, items]) => (
            <optgroup key={cat} label={cat.replace(/_/g, " ").toUpperCase()}>
              {items.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.title} ({p.gt_dy_shift !== 0 ? `Δy=${p.gt_dy_shift}px` : "control"})
                </option>
              ))}
            </optgroup>
          ))}
        </select>
        <button className="btn" onClick={onRunJumpArc}>
          Jump Arc
        </button>
        <InfoTip
          align="right"
          body="Counterfactual probes load exact 3-frame histories (jumps, mid-air ascents, freefall, and floor invariance controls). 'Jump Arc' steps a 6-frame jump automatically so you can watch Base and Low-Gravity separate."
        />
      </div>

      <div className="viewport-toolbar">
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <div className="seg-group">
            <button
              className={`btn ${viewMode === "ghost" ? "active" : ""}`}
              onClick={() => onViewModeChange("ghost")}
            >
              Ghost Diff
            </button>
            <button
              className={`btn ${viewMode === "split" ? "active" : ""}`}
              onClick={() => onViewModeChange("split")}
            >
              Split
            </button>
            <button
              className={`btn ${viewMode === "diff" ? "active" : ""}`}
              onClick={() => onViewModeChange("diff")}
            >
              Pixel Heat
            </button>
          </div>
          <InfoTip
            align="left"
            body="Ghost Diff overlays the Base prediction as a translucent blue ghost behind the amber Post-Trained sprite (amber patch borders mark discrete VQ token flips). Split shows both side by side; Pixel Heat amplifies RGB differences."
          />
        </div>
        <span className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
          {step ? `Act: ${step.action_name} · Step ${step.step_index}` : "Connecting..."}
        </span>
      </div>

      {/* Main Viewport + Controls Split inside right panel on wide screens */}
      <div className="viewport-inner-grid">
        <div>
          {step && viewMode === "split" ? (
            <div className="canvas-frame-wrap split-wrap">
              <div className="split-cell">
                <img src={step.base_frame} alt="Base prediction" className="pixel-img" />
                <span className="split-label">BASE (α=0.0)</span>
              </div>
              <div className="split-cell">
                <img src={step.post_frame} alt="Post-trained prediction" className="pixel-img" />
                <span className="split-label">LORA (α={step.alpha.toFixed(2)})</span>
              </div>
            </div>
          ) : (
            <div
              className="canvas-frame-wrap"
              onMouseLeave={() => onHoverPatch(null)}
            >
              {step && viewMode === "diff" ? (
                <PixelDiffCanvas baseSrc={step.base_frame} postSrc={step.post_frame} />
              ) : step ? (
                <>
                  <img src={step.post_frame} alt="Post-trained rollout" className="pixel-img" />
                  {step.alpha > 0 && (
                    <img src={step.base_frame} alt="Base ghost" className="pixel-img overlay-base" />
                  )}
                </>
              ) : null}

              {step && (
                <svg className="patch-svg" viewBox="0 0 64 64" preserveAspectRatio="none">
                  {Array.from({ length: 8 }).map((_, r) =>
                    Array.from({ length: 8 }).map((__, c) => {
                      const changed = step.changed_mask_8x8[r]?.[c] === 1;
                      const val = attnGrid ? attnGrid[r][c] : 0;
                      const norm = attnGrid ? Math.min(1, Math.abs(val) / maxAbsAttn) : 0;

                      let fill = "transparent";
                      if (attnGrid && norm > 0.04) {
                        if (attnMode === "delta" && !inspect?.query_patch) {
                          fill =
                            val >= 0
                              ? `rgba(45, 106, 79, ${(norm * 0.62).toFixed(3)})`
                              : `rgba(166, 58, 58, ${(norm * 0.62).toFixed(3)})`;
                        } else {
                          fill = `rgba(43, 76, 126, ${(norm * 0.62).toFixed(3)})`;
                        }
                      }

                      const isHovered =
                        hoveredPatch !== null && hoveredPatch[0] === r && hoveredPatch[1] === c;
                      const isLockedPatch =
                        inspect?.query_patch !== null &&
                        inspect?.query_patch?.[0] === r &&
                        inspect?.query_patch?.[1] === c;

                      return (
                        <rect
                          key={`${r}-${c}`}
                          x={c * 8}
                          y={r * 8}
                          width={8}
                          height={8}
                          fill={fill}
                          stroke={
                            isLockedPatch
                              ? "#FFFFFF"
                              : isHovered
                              ? "rgba(255,255,255,0.9)"
                              : changed
                              ? "rgba(223, 167, 74, 0.9)"
                              : "rgba(255,255,255,0.06)"
                          }
                          strokeWidth={isLockedPatch ? 0.9 : isHovered ? 0.6 : changed ? 0.55 : 0.2}
                          style={{ cursor: "crosshair" }}
                          onMouseEnter={() => onHoverPatch([r, c])}
                          onClick={() => onClickPatch([r, c])}
                        />
                      );
                    })
                  )}
                </svg>
              )}

              {step && (
                <div className="patch-hud">
                  <span>
                    {hoveredPatch
                      ? `Patch (${hoveredPatch[0]}, ${hoveredPatch[1]}) · px [${hoveredPatch[1] * 8}:${hoveredPatch[1] * 8 + 8}, ${hoveredPatch[0] * 8}:${hoveredPatch[0] * 8 + 8}]`
                      : inspect?.query_patch
                      ? `Locked Query (${inspect.query_patch[0]}, ${inspect.query_patch[1]})`
                      : "Hover or click any 8×8 patch"}
                  </span>
                  <span>
                    {focusedHead && attnGrid && hoveredPatch
                      ? `L${focusedHead.layer}·H${focusedHead.head}: ${attnGrid[hoveredPatch[0]][hoveredPatch[1]] >= 0 ? "+" : ""}${attnGrid[hoveredPatch[0]][hoveredPatch[1]].toFixed(3)}`
                      : focusedHead
                      ? `L${focusedHead.layer}·H${focusedHead.head} (${attnSource === "t" ? "t" : "t−1"})`
                      : ""}
                  </span>
                </div>
              )}
            </div>
          )}
        </div>

        <div className="viewport-side-controls">
          {/* Continuous LoRA Alpha Slider */}
          <div className="alpha-box">
            <div className="alpha-head">
              <span className="mono" style={{ fontSize: 11 }}>
                LoRA Scaling <strong style={{ color: "var(--ink)" }}>W₀ + α·ΔW</strong>{" "}
                <InfoTip body="Continuously dials the post-trained LoRA weight delta without retraining. α=0.0 is the frozen Base model, α=1.0 is trained Low Gravity (g=1), and α=1.5 extrapolates beyond training into ultra-low gravity." />
              </span>
              <span className="alpha-val mono">α = {alpha.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={1.5}
              step={0.05}
              value={alpha}
              onChange={(e) => onAlphaChange(parseFloat(e.target.value))}
              className="editorial-range"
            />
            <div className="alpha-snaps">
              {[
                { v: 0.0, label: "0.0 Base" },
                { v: 0.5, label: "0.5 Blend" },
                { v: 1.0, label: "1.0 LoRA" },
                { v: 1.5, label: "1.5 Extrap" },
              ].map((s) => (
                <button
                  key={s.v}
                  className={`btn ${Math.abs(alpha - s.v) < 0.01 ? "active" : ""}`}
                  onClick={() => onAlphaChange(s.v)}
                >
                  {s.label}
                </button>
              ))}
            </div>
          </div>

          {/* Action Pad */}
          <div className="action-pad">
            <button className="btn" onClick={() => onStepAction(1)}>
              LEFT [A]
            </button>
            <button className="btn" onClick={() => onStepAction(0)}>
              NOOP [S]
            </button>
            <button className="btn" onClick={() => onStepAction(2)}>
              RIGHT [D]
            </button>
            <button className="btn btn-primary" onClick={() => onStepAction(3)}>
              JUMP [SPC]
            </button>
            <button className="btn" onClick={onReset}>
              RESET [R]
            </button>
          </div>

          {/* Step History Scrubber */}
          {step && step.history_length > 1 && (
            <div className="timeline-row mono">
              <span>Timeline</span>
              <input
                type="range"
                min={0}
                max={Math.max(0, step.history_length - 1)}
                value={Math.min(step.step_index, step.history_length - 1)}
                onChange={(e) => onScrub(parseInt(e.target.value, 10))}
                className="editorial-range"
              />
              <span>
                {step.step_index}/{step.history_length - 1}
              </span>
            </div>
          )}

          {/* 3-KPI Strip */}
          <div className="kpi-strip">
            <div className="kpi-cell">
              <div className="kpi-label mono">
                Diverged{" "}
                <InfoTip
                  align="left"
                  body="How many of the 64 discrete 8×8 VQ-VAE tokens flipped between Base (α=0) and Post-Trained (α=current)."
                />
              </div>
              <div className="kpi-value mono">
                {step ? `${step.num_changed_patches}/64` : "--"}
              </div>
            </div>
            <div className="kpi-cell">
              <div className="kpi-label mono">
                Vertical Δy{" "}
                <InfoTip body="Difference in estimated player vertical centroid (Post − Base) in pixels. Negative Δy means the Low-Gravity model predicts the player higher in the air." />
              </div>
              <div className={`kpi-value mono ${dyClass}`}>
                {step ? `${step.dy_shift_px >= 0 ? "+" : ""}${step.dy_shift_px.toFixed(2)} px` : "--"}
              </div>
            </div>
            <div className="kpi-cell">
              <div className="kpi-label mono">
                Commit{" "}
                <InfoTip
                  align="right"
                  body="Earliest Transformer layer where Logit Lens predictions already match at least half of the final diverged patches."
                />
              </div>
              <div className="kpi-value mono">
                {step ? (step.commit_layer !== null ? `Layer ${step.commit_layer}` : "None") : "--"}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

import React from "react";
import { FocusedHead, InspectPayload, StepPayload } from "../types";
import { InfoTip } from "./InfoTip";

interface LogitLensSectionProps {
  step: StepPayload | null;
  inspect: InspectPayload | null;
  focusedHead: FocusedHead | null;
  onSelectLayer: (layer: number) => void;
}

export const DepthCurveChart: React.FC<{ step: StepPayload | null }> = ({ step }) => {
  const kl = step?.kl_max_curve ?? [0, 0, 0, 0, 0, 0];
  const res = step?.residual_deltas ?? [0, 0, 0, 0, 0, 0];
  const maxKl = Math.max(0.05, ...kl);
  const maxRes = Math.max(0.05, ...res);

  const w = 320;
  const h = 118;
  const padL = 32;
  const padR = 14;
  const padT = 12;
  const padB = 22;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const n = kl.length;

  const xAt = (i: number) => padL + (i / Math.max(1, n - 1)) * pw;
  const yKl = (v: number) => padT + ph * (1 - v / maxKl);
  const yRes = (v: number) => padT + ph * (1 - v / maxRes);

  const klPts = kl.map((v, i) => `${xAt(i).toFixed(1)},${yKl(v).toFixed(1)}`).join(" ");
  const resPts = res.map((v, i) => `${xAt(i).toFixed(1)},${yRes(v).toFixed(1)}`).join(" ");

  return (
    <div style={{ marginTop: 12 }}>
      <div
        className="mono"
        style={{
          display: "flex",
          justifyContent: "space-between",
          fontSize: 10,
          color: "var(--ink-muted)",
          marginBottom: 4,
        }}
      >
        <span>
          Divergence Across Depth{" "}
          <InfoTip body="Tracks how quickly Post-Trained predictions pull away from Base across layers 0→5. A sharp upward kink marks the layer where the physics rule shift executes." />
        </span>
        <span>
          <span style={{ color: "var(--accent)" }}>━ Max KL</span>{" "}
          <span style={{ color: "var(--ink)" }}>╌ ‖Δh_l‖₂</span>
        </span>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        style={{
          width: "100%",
          height: "auto",
          border: "1px solid var(--border)",
          background: "var(--surface)",
        }}
      >
        {[0, 0.5, 1].map((t) => {
          const y = padT + ph * (1 - t);
          return (
            <g key={t}>
              <line
                x1={padL}
                x2={w - padR}
                y1={y}
                y2={y}
                stroke="var(--border)"
                strokeDasharray="2 2"
              />
              <text
                x={padL - 4}
                y={y + 3}
                textAnchor="end"
                fontSize={8}
                fontFamily="var(--font-mono)"
                fill="var(--ink-muted)"
              >
                {(maxKl * t).toFixed(1)}
              </text>
            </g>
          );
        })}

        {step?.commit_layer !== null && step?.commit_layer !== undefined && (
          <line
            x1={xAt(step.commit_layer)}
            x2={xAt(step.commit_layer)}
            y1={padT}
            y2={padT + ph}
            stroke="var(--accent)"
            strokeWidth={1}
            strokeDasharray="3 2"
          />
        )}

        <polyline fill="none" stroke="var(--ink)" strokeWidth={1.4} strokeDasharray="4 2" points={resPts} />
        <polyline fill="none" stroke="var(--accent)" strokeWidth={2} points={klPts} />

        {kl.map((v, i) => (
          <g key={i}>
            <circle
              cx={xAt(i)}
              cy={yKl(v)}
              r={step?.commit_layer === i ? 4 : 2.5}
              fill={step?.commit_layer === i ? "var(--accent)" : "var(--surface)"}
              stroke="var(--accent)"
              strokeWidth={1.5}
            />
            <text
              x={xAt(i)}
              y={h - 6}
              textAnchor="middle"
              fontSize={9}
              fontFamily="var(--font-mono)"
              fill="var(--ink-muted)"
            >
              L{i}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
};

export const LogitLensInteractive: React.FC<LogitLensSectionProps> = ({
  step,
  inspect,
  focusedHead,
  onSelectLayer,
}) => {
  const nLayers = step?.residual_deltas.length ?? 6;

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <div className="panel-kicker mono">Interactive · Layer-by-Layer VQ Decode</div>
          <h3 className="panel-title serif">
            Logit Lens Trajectory Comparison{" "}
            <InfoTip body="Each column decodes the intermediate residual state h_l directly through the frozen final LayerNorm, unembedding head, and VQ-VAE decoder—showing what frame the model would predict if it stopped at Layer l." />
          </h3>
        </div>
        <span className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
          α = {step ? step.alpha.toFixed(2) : "1.00"} ·{" "}
          {step?.commit_layer !== null && step?.commit_layer !== undefined
            ? `Commit: L${step.commit_layer}`
            : "No flip"}
        </span>
      </div>

      {/* Top Row: Post-Trained (LoRA) */}
      <div className="lens-row-label mono">
        <span>Post-Trained LoRA (α = {step?.alpha.toFixed(2) ?? "1.00"})</span>
        <span style={{ color: "var(--ink-muted)" }}>Click any layer to inspect its heads above</span>
      </div>
      <div className="lens-strip" style={{ marginBottom: 14 }}>
        {Array.from({ length: nLayers }).map((_, l) => {
          const postImg = inspect?.logit_lens_post_frames[l];
          const isCommit = step?.commit_layer === l;
          const isFocused = focusedHead?.layer === l;
          const chg = step?.lens_changed_counts[l] ?? 0;
          const klMax = step?.kl_max_curve[l] ?? 0;

          return (
            <div
              key={`post-${l}`}
              className={`lens-card ${isCommit ? "commit-card" : ""} ${isFocused ? "focused-card" : ""}`}
              onClick={() => onSelectLayer(l)}
              title={`Layer ${l} Post-Trained decode · ${chg} patches differ from Base · max KL = ${klMax.toFixed(3)}`}
            >
              {postImg ? (
                <img src={postImg} alt={`Layer ${l} LoRA`} className="lens-card-img" />
              ) : (
                <div className="lens-card-img" />
              )}
              <div className="lens-meta mono">
                <strong>
                  L{l}
                  {isCommit ? " ★" : ""}
                </strong>
                <span>{chg}Δ</span>
              </div>
              <div className="lens-sub mono">KL {klMax.toFixed(2)}</div>
            </div>
          );
        })}
      </div>

      {/* Bottom Row: Base Model (alpha=0.0) */}
      <div className="lens-row-label mono">
        <span>Frozen Base World Model (α = 0.00)</span>
        <span style={{ color: "var(--ink-muted)" }}>Reference Standard Gravity (g = 2)</span>
      </div>
      <div className="lens-strip">
        {Array.from({ length: nLayers }).map((_, l) => {
          const baseImg = inspect?.logit_lens_base_frames[l];
          const isCommit = step?.commit_layer === l;

          return (
            <div
              key={`base-${l}`}
              className={`lens-card ${isCommit ? "commit-card" : ""}`}
              onClick={() => onSelectLayer(l)}
              title={`Layer ${l} Frozen Base decode (α=0.00)`}
            >
              {baseImg ? (
                <img src={baseImg} alt={`Layer ${l} Base`} className="lens-card-img" />
              ) : (
                <div className="lens-card-img" />
              )}
              <div className="lens-meta mono">
                <strong>L{l}</strong>
                <span>base</span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

import React, { useState } from "react";
import { FocusedHead, StepPayload, WeightDiffReport } from "../types";

interface NarratorPanelProps {
  step: StepPayload | null;
  weightDiff: WeightDiffReport | null;
  focusedHead: FocusedHead | null;
  onFocusHead: (h: FocusedHead) => void;
}

const REGION_DISPLAY: Record<string, string> = {
  player_t: "Player (frame t)",
  player_tm1: "Player (frame t−1)",
  air_above_player: "Air above player",
  floor_below_player: "Floor below player",
  platforms: "Platforms",
  walls: "Walls / ceiling",
};

function SvdSparkline({ values }: { values: number[] }) {
  if (!values.length) return <span className="mono">--</span>;
  const maxV = Math.max(1e-6, ...values);
  const w = 64;
  const h = 16;
  const barW = Math.max(4, Math.floor((w - values.length * 2) / values.length));

  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} style={{ display: "block" }}>
      {values.map((v, i) => {
        const bh = Math.max(1, (v / maxV) * (h - 2));
        return (
          <rect
            key={i}
            x={i * (barW + 2)}
            y={h - bh}
            width={barW}
            height={bh}
            fill="var(--accent)"
            opacity={0.95 - i * 0.08}
          />
        );
      })}
    </svg>
  );
}

function AttnMlpChart({ diff }: { diff: WeightDiffReport }) {
  const maxVal = Math.max(
    1e-5,
    ...diff.layers.flatMap((l) => [l.attn_relative_norm, l.mlp_relative_norm])
  );
  const w = 300;
  const h = 110;
  const padL = 32;
  const padB = 22;
  const padT = 10;
  const plotW = w - padL - 10;
  const plotH = h - padB - padT;
  const groupW = plotW / diff.layers.length;

  return (
    <div style={{ margin: "12px 0" }}>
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
        <span>Layer Weight Shift (‖ΔW‖/‖W₀‖)</span>
        <span>
          <span style={{ color: "var(--accent)" }}>■ Attn</span>{" "}
          <span style={{ color: "var(--ink)" }}>■ MLP</span>
        </span>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        style={{ width: "100%", height: "auto", border: "1px solid var(--border)", background: "var(--surface)" }}
      >
        {/* Dotted hairline grid */}
        {[0, 0.5, 1].map((t) => {
          const y = padT + plotH * (1 - t);
          return (
            <g key={t}>
              <line
                x1={padL}
                x2={w - 8}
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
                {(maxVal * t * 100).toFixed(0)}%
              </text>
            </g>
          );
        })}

        {diff.layers.map((l, idx) => {
          const x0 = padL + idx * groupW + 6;
          const bw = Math.max(6, (groupW - 16) / 2);
          const hAttn = (l.attn_relative_norm / maxVal) * plotH;
          const hMlp = (l.mlp_relative_norm / maxVal) * plotH;
          return (
            <g key={l.layer}>
              <rect
                x={x0}
                y={padT + plotH - hAttn}
                width={bw}
                height={Math.max(1, hAttn)}
                fill="var(--accent)"
              />
              <rect
                x={x0 + bw + 2}
                y={padT + plotH - hMlp}
                width={bw}
                height={Math.max(1, hMlp)}
                fill="var(--ink)"
              />
              <text
                x={x0 + bw}
                y={h - 6}
                textAnchor="middle"
                fontSize={9}
                fontFamily="var(--font-mono)"
                fill="var(--ink-muted)"
              >
                L{l.layer}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export const NarratorPanel: React.FC<NarratorPanelProps> = ({
  step,
  weightDiff,
  focusedHead,
  onFocusHead,
}) => {
  const [tab, setTab] = useState<"live" | "report">("live");

  const activeRegions =
    step && focusedHead
      ? step.region_shifts[focusedHead.layer]?.[focusedHead.head] ?? null
      : null;

  const maxRegionShift = activeRegions
    ? Math.max(5, ...Object.values(activeRegions).map((v) => Math.abs(v)))
    : 10;

  return (
    <section className="panel pane-narrator">
      <div className="panel-header">
        <div>
          <div className="panel-kicker mono">03 · Plain-English Diff Synthesizer</div>
          <h2 className="panel-title serif">Grounded Circuit Narrator</h2>
        </div>
      </div>

      <div className="tab-bar">
        <button
          className={`tab-btn ${tab === "live" ? "active" : ""}`}
          onClick={() => setTab("live")}
        >
          Live Circuit Log
        </button>
        <button
          className={`tab-btn ${tab === "report" ? "active" : ""}`}
          onClick={() => setTab("report")}
        >
          Model Patch Notes
        </button>
      </div>

      {tab === "live" ? (
        <div>
          {step?.narration.map((item, idx) => (
            <article key={idx} className={`narr-card ${item.kind}`}>
              <div className="narr-card-head">
                <span className="narr-card-title">{item.title}</span>
                {item.citations.length > 0 && (
                  <div className="cite-row">
                    {item.citations.map((c, ci) => (
                      <button
                        key={ci}
                        type="button"
                        className="cite-chip"
                        onClick={() =>
                          onFocusHead({ layer: c.layer, head: c.head ?? 0 })
                        }
                      >
                        L{c.layer}
                        {c.head !== undefined ? `·H${c.head}` : ""}
                      </button>
                    ))}
                  </div>
                )}
              </div>
              <p className="narr-card-text">{item.text}</p>
            </article>
          ))}

          {/* Focused Head Semantic Region Shift Diverging Bars */}
          {focusedHead && activeRegions && (
            <div className="region-box">
              <div className="section-subhead" style={{ marginBottom: 8 }}>
                <h3 className="serif" style={{ fontSize: 13 }}>
                  Attention Mass Shift: L{focusedHead.layer}·H{focusedHead.head}
                </h3>
                <span className="mono" style={{ fontSize: 10, color: "var(--ink-muted)" }}>
                  Post − Base (pp)
                </span>
              </div>
              {Object.entries(REGION_DISPLAY).map(([key, label]) => {
                const val = activeRegions[key] ?? 0;
                const pct = Math.min(50, (Math.abs(val) / maxRegionShift) * 50);
                return (
                  <div key={key} className="region-row">
                    <span style={{ color: "var(--ink-muted)" }}>{label}</span>
                    <div className="region-track">
                      <div className="region-center" />
                      {val >= 0 ? (
                        <div
                          className="region-bar pos"
                          style={{ left: "50%", width: `${pct}%` }}
                        />
                      ) : (
                        <div
                          className="region-bar neg"
                          style={{ left: `${50 - pct}%`, width: `${pct}%` }}
                        />
                      )}
                    </div>
                    <span
                      className={`mono ${val > 0.2 ? "dir-pos" : val < -0.2 ? "dir-neg" : ""}`}
                      style={{ textAlign: "right" }}
                    >
                      {val >= 0 ? "+" : ""}
                      {val.toFixed(1)}%
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      ) : weightDiff ? (
        <div>
          <div className="headline-quote serif">{weightDiff.patch_notes.headline}</div>

          {weightDiff.patch_notes.bullets.map((b, i) => (
            <article key={i} className="narr-card">
              <div className="narr-card-head">
                <span className="narr-card-title">{b.title}</span>
                {b.citations.length > 0 && (
                  <div className="cite-row">
                    {b.citations.map((c, ci) => (
                      <button
                        key={ci}
                        type="button"
                        className="cite-chip"
                        onClick={() => {
                          onFocusHead({ layer: c.layer, head: c.head ?? 0 });
                          setTab("live");
                        }}
                      >
                        L{c.layer}
                        {c.head !== undefined ? `·H${c.head}` : c.module ? `·${c.module}` : ""}
                      </button>
                    ))}
                  </div>
                )}
              </div>
              <p className="narr-card-text">{b.text}</p>
            </article>
          ))}

          <AttnMlpChart diff={weightDiff} />

          <div className="section-subhead" style={{ marginTop: 14 }}>
            <h3 className="serif" style={{ fontSize: 13 }}>
              Top Modified Modules (SVD Spectrum)
            </h3>
            <span className="mono" style={{ fontSize: 10, color: "var(--ink-muted)" }}>
              r={weightDiff.top_modules[0]?.rank ?? 8}
            </span>
          </div>
          <table className="mod-table">
            <thead>
              <tr>
                <th>Module</th>
                <th>‖ΔW‖/‖W₀‖</th>
                <th>r_eff</th>
                <th>Align</th>
                <th>σ₁…σ_r</th>
              </tr>
            </thead>
            <tbody>
              {weightDiff.top_modules.slice(0, 6).map((m, i) => (
                <tr key={i}>
                  <td className="mono">
                    L{m.layer}.{m.module}
                  </td>
                  <td className="mono">{(m.relative_norm * 100).toFixed(1)}%</td>
                  <td className="mono">{m.effective_rank.toFixed(2)}</td>
                  <td className="mono">{(m.subspace_alignment * 100).toFixed(0)}%</td>
                  <td>
                    <SvdSparkline values={m.singular_values} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>
          Loading weight diff diagnostics...
        </p>
      )}
    </section>
  );
};

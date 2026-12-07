import React from "react";
import { FocusedHead, StepPayload, WeightDiffReport } from "../types";
import { InfoTip } from "./InfoTip";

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
  const w = 68;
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

export const RegionShiftBox: React.FC<{
  step: StepPayload | null;
  focusedHead: FocusedHead | null;
  regionLabels?: Record<string, string>;
}> = ({ step, focusedHead, regionLabels = REGION_DISPLAY }) => {
  const activeRegions =
    step && focusedHead
      ? step.region_shifts[focusedHead.layer]?.[focusedHead.head] ?? null
      : null;

  if (!focusedHead || !activeRegions) return null;

  const maxRegionShift = Math.max(5, ...Object.values(activeRegions).map((v) => Math.abs(v)));

  return (
    <div className="region-box">
      <div className="section-subhead" style={{ marginBottom: 8 }}>
        <h4 className="serif" style={{ margin: 0, fontSize: 13 }}>
          Region Mass Shift: L{focusedHead.layer}·H{focusedHead.head}{" "}
          <InfoTip body="Exact percentage-point shift in attention mass (Post − Base) summed over the 8×8 semantic patch masks from the environment." />
        </h4>
        <span className="mono" style={{ fontSize: 10, color: "var(--ink-muted)" }}>
          Post − Base (pp)
        </span>
      </div>
      {Object.entries(regionLabels).map(([key, label]) => {
        const val = activeRegions[key] ?? 0;
        const pct = Math.min(50, (Math.abs(val) / maxRegionShift) * 50);
        return (
          <div key={key} className="region-row">
            <span style={{ color: "var(--ink-muted)" }}>{label}</span>
            <div className="region-track">
              <div className="region-center" />
              {val >= 0 ? (
                <div className="region-bar pos" style={{ left: "50%", width: `${pct}%` }} />
              ) : (
                <div className="region-bar neg" style={{ left: `${50 - pct}%`, width: `${pct}%` }} />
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
  );
};

export const WeightDiffVisuals: React.FC<{
  weightDiff: WeightDiffReport | null;
  onFocusHead: (h: FocusedHead) => void;
}> = ({ weightDiff, onFocusHead }) => {
  if (!weightDiff) {
    return (
      <div className="panel">
        <p className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>
          Loading weight diff diagnostics...
        </p>
      </div>
    );
  }

  const maxVal = Math.max(
    1e-5,
    ...weightDiff.layers.flatMap((l) => [l.attn_relative_norm, l.mlp_relative_norm])
  );
  const w = 440;
  const h = 138;
  const padL = 36;
  const padB = 22;
  const padT = 12;
  const plotW = w - padL - 12;
  const plotH = h - padB - padT;
  const groupW = plotW / weightDiff.layers.length;

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <div className="panel-kicker mono">Interactive · Static Weight &amp; SVD Diagnostics</div>
          <h3 className="panel-title serif">
            Where LoRA Rewrote the Weights{" "}
            <InfoTip body="Static offline analysis of ΔW = (s/r)·B·A computed via exact QR-SVD across all 36 LoRA-adapted projection matrices (Q/K/V/O + MLP fc1/fc2 × 6 layers)." />
          </h3>
        </div>
        <span className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
          r_eff avg = {weightDiff.summary.mean_effective_rank.toFixed(2)} /{" "}
          {weightDiff.top_modules[0]?.rank ?? 8}
        </span>
      </div>

      {/* Attn vs MLP Chart */}
      <div style={{ marginBottom: 16 }}>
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
            Layer-by-Layer Attention vs. MLP Shift (‖ΔW‖/‖W₀‖){" "}
            <InfoTip body="Compares relative update magnitude in self-attention projections (Q/K/V/O) against feed-forward MLP blocks (fc1/fc2) at every layer." />
          </span>
          <span>
            <span style={{ color: "var(--accent)" }}>■ Attention</span>{" "}
            <span style={{ color: "var(--ink)" }}>■ MLP</span>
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
            const y = padT + plotH * (1 - t);
            return (
              <g key={t}>
                <line
                  x1={padL}
                  x2={w - 10}
                  y1={y}
                  y2={y}
                  stroke="var(--border)"
                  strokeDasharray="2 2"
                />
                <text
                  x={padL - 5}
                  y={y + 3}
                  textAnchor="end"
                  fontSize={9}
                  fontFamily="var(--font-mono)"
                  fill="var(--ink-muted)"
                >
                  {(maxVal * t * 100).toFixed(0)}%
                </text>
              </g>
            );
          })}

          {weightDiff.layers.map((l, idx) => {
            const x0 = padL + idx * groupW + 10;
            const bw = Math.max(10, (groupW - 24) / 2);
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
                  x={x0 + bw + 3}
                  y={padT + plotH - hMlp}
                  width={bw}
                  height={Math.max(1, hMlp)}
                  fill="var(--ink)"
                />
                <text
                  x={x0 + bw + 1}
                  y={h - 6}
                  textAnchor="middle"
                  fontSize={10}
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

      {/* Top Modified Modules SVD Table + Top Heads side-by-side */}
      <div className="weight-tables-grid">
        <div>
          <div className="section-subhead">
            <h4 className="serif" style={{ margin: 0, fontSize: 13 }}>
              Top Modified Modules (SVD)
            </h4>
            <InfoTip
              align="right"
              body="r_eff (spectral effective rank) near 1 means a surgical single-direction edit; near 8 means full-rank capacity used. Align measures overlap with W₀'s top-16 singular subspace (low = new orthogonal 'intruder' direction)."
            />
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

        <div>
          <div className="section-subhead">
            <h4 className="serif" style={{ margin: 0, fontSize: 13 }}>
              Top Modified Heads (Q/K/V/O)
            </h4>
            <InfoTip
              align="right"
              body="Per-head slice norms across Q, K, V, and O projections. High Q/K shifts change WHERE a head looks; high V/O shifts change WHAT signal it writes into the residual stream. Click any row to focus that head."
            />
          </div>
          <table className="mod-table">
            <thead>
              <tr>
                <th>Head</th>
                <th>Avg</th>
                <th>Q</th>
                <th>K</th>
                <th>V</th>
                <th>O</th>
              </tr>
            </thead>
            <tbody>
              {weightDiff.top_heads.slice(0, 6).map((hd, i) => (
                <tr
                  key={i}
                  className="clickable-row"
                  onClick={() => onFocusHead({ layer: hd.layer, head: hd.head })}
                >
                  <td className="mono" style={{ fontWeight: 600, color: "var(--accent)" }}>
                    L{hd.layer}·H{hd.head}
                  </td>
                  <td className="mono">{(hd.relative_norm * 100).toFixed(1)}%</td>
                  <td className="mono">{(hd.q_rel * 100).toFixed(0)}%</td>
                  <td className="mono">{(hd.k_rel * 100).toFixed(0)}%</td>
                  <td className="mono">{(hd.v_rel * 100).toFixed(0)}%</td>
                  <td className="mono">{(hd.o_rel * 100).toFixed(0)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};

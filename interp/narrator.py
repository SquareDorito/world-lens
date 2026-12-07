"""Grounded, 100% deterministic English Diff Synthesizer for weight diffs and live step traces.

Every sentence cites exact layer/head/module indices and measured norm, SVD, KL, or
semantic attention shifts—zero generic boilerplate and zero hallucination.
Defines a pluggable NarratorBackend protocol so an optional LLM backend can be added later.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Protocol

from interp.tracer import REGION_LABELS


class NarratorBackend(Protocol):
    def synthesize_model_report(
        self,
        weight_diff: Dict[str, object],
        probe_divergence: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]: ...

    def synthesize_step_narration(
        self,
        trace: Dict[str, object],
        action_name: str = "NOOP",
    ) -> List[Dict[str, object]]: ...


class DeterministicNarrator:
    """Deterministic template narrator grounded strictly in measured tensor diagnostics."""

    def synthesize_model_report(
        self,
        weight_diff: Dict[str, object],
        probe_divergence: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        adapter = weight_diff.get("adapter", {})
        adapter_title = str(adapter.get("title") or adapter.get("name") or "LoRA Adapter")
        summary = weight_diff["summary"]
        layers = weight_diff["layers"]
        top_modules = weight_diff["top_modules"]
        top_heads = weight_diff["top_heads"]

        max_layer = int(summary["max_layer"])
        max_layer_entry = layers[max_layer]
        max_layer_pct = float(max_layer_entry["relative_norm"]) * 100.0
        mean_eff_r = float(summary["mean_effective_rank"])
        mean_align = float(summary["mean_subspace_alignment"]) * 100.0
        ratio = float(summary["attn_vs_mlp_ratio"])

        dominant_locus = "attention projections" if ratio >= 1.05 else ("MLP blocks" if ratio <= 0.95 else "both attention and MLP blocks evenly")
        headline = (
            f"{adapter_title} concentrates weight updates in Layer {max_layer} "
            f"({max_layer_pct:.1f}% relative shift), prioritizing {dominant_locus} "
            f"with mean effective rank {mean_eff_r:.2f}."
        )

        bullets: List[Dict[str, object]] = []

        # 1. Top modified module & rank structure
        if top_modules:
            m0 = top_modules[0]
            m1 = top_modules[1] if len(top_modules) > 1 else None
            rank_desc = (
                "surgical low-rank edit"
                if float(m0["effective_rank"]) < 2.5
                else "multi-directional adaptation"
            )
            align_desc = (
                f"aligns {float(m0['subspace_alignment']) * 100:.0f}% with base singular directions"
                if float(m0["subspace_alignment"]) >= 0.4
                else f"writes largely orthogonal directions ({float(m0['subspace_alignment']) * 100:.0f}% base-subspace overlap)"
            )
            extra = (
                f", followed by Layer {m1['layer']} `{m1['module']}` ({float(m1['relative_norm']) * 100:.1f}%)"
                if m1
                else ""
            )
            bullets.append(
                {
                    "kind": "weights",
                    "title": "Primary Weight Hotspot",
                    "text": (
                        f"Layer {m0['layer']} `{m0['module']}` absorbed the largest relative update "
                        f"(||ΔW||/||W0|| = {float(m0['relative_norm']) * 100:.1f}%, eff. rank {float(m0['effective_rank']):.2f} — "
                        f"{rank_desc}; {align_desc}){extra}."
                    ),
                    "citations": [{"layer": int(m0["layer"]), "module": str(m0["module"])}],
                }
            )

        # 2. Top modified attention heads
        if top_heads:
            h0 = top_heads[0]
            h1 = top_heads[1] if len(top_heads) > 1 else None
            h_cite = [{"layer": int(h0["layer"]), "head": int(h0["head"])}]
            second = ""
            if h1:
                second = f" and L{h1['layer']}·H{h1['head']} ({float(h1['relative_norm']) * 100:.1f}%)"
                h_cite.append({"layer": int(h1["layer"]), "head": int(h1["head"])})
            bullets.append(
                {
                    "kind": "heads",
                    "title": "Most-Modified Attention Heads",
                    "text": (
                        f"Head-level Q/K/V/O norms peak at L{h0['layer']}·H{h0['head']} "
                        f"({float(h0['relative_norm']) * 100:.1f}% relative shift: "
                        f"Q={float(h0['q_rel']) * 100:.1f}%, K={float(h0['k_rel']) * 100:.1f}%, "
                        f"V={float(h0['v_rel']) * 100:.1f}%, O={float(h0['o_rel']) * 100:.1f}%){second}."
                    ),
                    "citations": h_cite,
                }
            )

        # 3. Attention vs MLP & subspace geometry
        bullets.append(
            {
                "kind": "geometry",
                "title": "SVD & Subspace Geometry",
                "text": (
                    f"Across all {len(layers)} layers, Attention/MLP shift ratio is {ratio:.2f}×, "
                    f"average effective rank is {mean_eff_r:.2f} (out of max r={top_modules[0]['rank'] if top_modules else 8}), "
                    f"and average alignment with W0's top-16 singular subspace is {mean_align:.1f}%."
                ),
                "citations": [{"layer": max_layer}],
            }
        )

        # 4. Behavioral probe scorecard (when available)
        if probe_divergence and "alpha_sweep" in probe_divergence:
            sweep = probe_divergence["alpha_sweep"]
            a0 = sweep.get("0.0", {})
            a1 = sweep.get("1.0", {})
            if a0 and a1:
                bullets.append(
                    {
                        "kind": "behavior",
                        "title": "Counterfactual Probe Separation",
                        "text": (
                            f"At α=1.0, accuracy on divergent airborne/jump probes rose from "
                            f"{float(a0.get('divergent_acc_vs_low', 0.0)) * 100:.1f}% (Base) to "
                            f"{float(a1.get('divergent_acc_vs_low', 0.0)) * 100:.1f}% (LoRA) "
                            f"with mean vertical shift {float(a1.get('mean_dy_shift_divergent_px', 0.0)):+.2f} px/step, "
                            f"while floor invariance controls stayed at "
                            f"{float(a1.get('control_acc_vs_base', 0.0)) * 100:.1f}% agreement with Base."
                        ),
                        "citations": [],
                    }
                )

        return {
            "headline": headline,
            "bullets": bullets,
        }

    def synthesize_step_narration(
        self,
        trace: Dict[str, object],
        action_name: str = "NOOP",
    ) -> List[Dict[str, object]]:
        alpha = float(trace["alpha"])
        num_changed = int(trace["num_changed_patches"])
        dy = float(trace["dy_shift_px"])
        dx = float(trace["dx_shift_px"])
        res_deltas: List[float] = list(trace["residual_deltas"])
        kl_curve: List[float] = list(trace["kl_curve"])
        kl_max_curve: List[float] = list(trace["kl_max_curve"])
        commit_layer: Optional[int] = trace.get("commit_layer")
        head_scores: List[List[float]] = trace["head_shift_scores"]
        region_shifts: List[List[Dict[str, float]]] = trace["region_shifts"]

        items: List[Dict[str, object]] = []

        # 1. Behavioral outcome bullet
        if abs(alpha) < 1e-3:
            items.append(
                {
                    "kind": "verdict",
                    "title": "Base Model Active (α = 0.00)",
                    "text": (
                        f"On action `{action_name}`, LoRA scaling is α=0.00 so Base and Post-Trained "
                        f"outputs are bit-identical (0 diverged patches, max KL = 0.000). "
                        f"Move α > 0 to observe trajectory and circuit divergence."
                    ),
                    "citations": [],
                }
            )
            return items

        if num_changed == 0:
            peak_l = int(max(range(len(res_deltas)), key=lambda i: res_deltas[i]))
            items.append(
                {
                    "kind": "verdict",
                    "title": "Rule Invariance Held",
                    "text": (
                        f"On action `{action_name}` at α={alpha:.2f}, all 64 spatial tokens agree with Base "
                        f"(0 patches diverged; max Logit-Lens KL={max(kl_max_curve):.3f}, peak ||Δh_{peak_l}||={res_deltas[peak_l]:.3f}). "
                        f"LoRA leaves grounded/non-gravity dynamics intact."
                    ),
                    "citations": [{"layer": peak_l}],
                }
            )
        else:
            direction = "higher (upward)" if dy < -0.15 else ("lower (downward)" if dy > 0.15 else "horizontally shifted")
            items.append(
                {
                    "kind": "verdict",
                    "title": f"Trajectory Diverged ({num_changed} Patches)",
                    "text": (
                        f"On action `{action_name}` at α={alpha:.2f}, {num_changed}/64 patches diverged from Base, "
                        f"shifting the predicted player {abs(dy):.2f} px {direction} "
                        f"(Δy={dy:+.2f} px, Δx={dx:+.2f} px)."
                    ),
                    "citations": [],
                }
            )

        # 2. Logit Lens commit layer & residual buildup
        peak_res_l = int(max(range(len(res_deltas)), key=lambda i: res_deltas[i]))
        if commit_layer is not None:
            prev_kl = kl_max_curve[commit_layer - 1] if commit_layer > 0 else 0.0
            cur_kl = kl_max_curve[commit_layer]
            items.append(
                {
                    "kind": "logit_lens",
                    "title": f"Logit Lens Commit: Layer {commit_layer}",
                    "text": (
                        f"The trajectory flip first commits at Layer {commit_layer} "
                        f"(max patch KL rises from {prev_kl:.3f} → {cur_kl:.3f}; "
                        f"||Δh_{commit_layer}||={res_deltas[commit_layer]:.3f}), "
                        f"peaking in residual divergence at Layer {peak_res_l} (||Δh_{peak_res_l}||={res_deltas[peak_res_l]:.3f})."
                    ),
                    "citations": [{"layer": int(commit_layer)}, {"layer": peak_res_l}],
                }
            )
        else:
            items.append(
                {
                    "kind": "logit_lens",
                    "title": f"Peak Activation Shift: Layer {peak_res_l}",
                    "text": (
                        f"Residual stream divergence peaks at Layer {peak_res_l} "
                        f"(||Δh_{peak_res_l}||={res_deltas[peak_res_l]:.3f}, mean KL={kl_curve[peak_res_l]:.4f})."
                    ),
                    "citations": [{"layer": peak_res_l}],
                }
            )

        # 3. Top 2 shifted attention heads with semantic region attribution
        ranked_heads: List[tuple[float, int, int]] = []
        for l_idx, row in enumerate(head_scores):
            for h_idx, score in enumerate(row):
                ranked_heads.append((float(score), l_idx, h_idx))
        ranked_heads.sort(reverse=True)

        for rank_i, (score, l_idx, h_idx) in enumerate(ranked_heads[:2]):
            if score < 1e-4:
                continue
            rshifts = region_shifts[l_idx][h_idx]
            pos_reg, pos_val = max(rshifts.items(), key=lambda kv: kv[1])
            neg_reg, neg_val = min(rshifts.items(), key=lambda kv: kv[1])

            parts: List[str] = []
            if pos_val > 0.2:
                parts.append(f"+{pos_val:.1f}% onto {REGION_LABELS.get(pos_reg, pos_reg)}")
            if neg_val < -0.2:
                parts.append(f"{neg_val:.1f}% from {REGION_LABELS.get(neg_reg, neg_reg)}")
            region_phrase = (
                "shifted attention " + " and ".join(parts)
                if parts
                else "rebalanced fine-grained patch attention around the player"
            )

            items.append(
                {
                    "kind": "attention",
                    "title": f"{'Lead' if rank_i == 0 else 'Secondary'} Shifted Head: L{l_idx}·H{h_idx}",
                    "text": (
                        f"Layer {l_idx} Head {h_idx} {region_phrase} "
                        f"(total |ΔAttn| = {score:.3f}, layer ||Δh_{l_idx}|| = {res_deltas[l_idx]:.3f})."
                    ),
                    "citations": [{"layer": l_idx, "head": h_idx}],
                }
            )

        return items

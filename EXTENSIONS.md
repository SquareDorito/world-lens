# Open Extensions & Future Roadmap (`world-lens`)

This document tracks deferred features and research extensions intentionally kept out of v1 so the initial system stays lean, fast, and rock-solid, while preserving clean architectural seams to plug them in later.

---

## 1. Additional Rule-Shift LoRA Adapters
- **Status**: Planned (v1 ships `low_gravity`; adapter loader already scans `checkpoints/adapters/*.pt` and `PhysicsConfig` already supports all flags).
- **Candidates**:
  - `ice_friction` (`friction=0` on floor/platforms — sliding momentum shift)
  - `inverted_controls` (`invert_controls=True` — action-to-direction remapping, great contrast with gravity because it should localize sharply to early action-embedding/attention layers)
  - `super_jump` (`jump_vel=-11` — impulse change without changing airborne acceleration)
  - `double_gravity` (`gravity=3`)
- **UI hook**: Adapter dropdown in the header + side-by-side adapter weight-diff comparison view.

## 2. Tuned Lens Calibration Probes (`interp/tuned_lens.py`)
- **Status**: Planned (v1 uses raw Logit Lens `lm_head(ln_f(h_l))` + per-layer KL divergence).
- **Why**: Training a tiny frozen-backbone affine layer `Linear(d_model, d_model)` per intermediate layer (~15 seconds on M1 MPS) sharpens early-layer (Layers 0–1) decoded mini-frames when raw Logit Lens is noisy.

## 3. Causal Intervention Tools (Head Ablation & Activation Patching)
- **Status**: Planned (v1 provides observational attention/residual X-rays).
- **Idea**: Click any `(layer, head)` in the X-Ray to **zero-ablate** or **patch Base ↔ Post-Trained activations** live during play, directly verifying whether the narrator's top-cited head is *causally necessary* for the low-gravity trajectory.

## 4. Optional LLM Narrator Polish (`NarratorBackend`)
- **Status**: Planned (`interp/narrator.py` defines a pluggable `NarratorBackend` protocol; v1 uses `DeterministicNarrator`).
- **Idea**: Add an optional Gemini-powered `LLMNarratorBackend` (strictly fed verified JSON telemetry—never free-form) with a UI toggle between "Deterministic" and "AI Polish".

## 5. Multi-Step Rollout / Scheduled-Sampling Fine-Tuning
- **Status**: Planned (v1 uses 2% input-token noise regularization during teacher-forced training).
- **Idea**: Fine-tune on 4–8 step unrolled closed-loop trajectories to extend drift-free Imagination Mode horizons to 200+ steps.

## 6. Raster-Order Autoregressive Decoding Mode
- **Status**: Planned (v1 uses spatially parallel next-frame decoding for `< 15 ms/frame` real-time play and simultaneous full-frame Logit Lens).
- **Idea**: Add an optional raster-order AR head/comparison script to contrast attention patterns and Logit Lens behavior between parallel and token-by-token autoregressive world models.

## 7. Multi-Entity & External Environments (e.g., Moving Hazards, Crafter)
- **Status**: Planned.
- **Idea**: Add moving hazards/projectiles to `env/platformer.py` (rule shift: hazard bounce vs. pass-through) or plug in a Crafter environment adapter when running on larger GPU hardware.

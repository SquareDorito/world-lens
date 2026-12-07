# world-lens

Interactive post-training & mechanistic interpretability playground for discrete world models.

`world-lens` trains a compact, hackable discrete world model on a deterministic 2D pixel platformer, post-trains it via custom LoRA on an isolated physics rule shift (**Standard Gravity → Low Gravity**), and exposes an interactive visual workbench to inspect how post-training rewires weights ($\Delta W = \frac{s}{r} B A$), spatial attention heads, and layer-by-layer Logit Lens predictions in real time.

## Architecture

- **`env/`** — Deterministic $64 \times 64$ RGB 2D pixel platformer with integer physics, surgical physics toggles, exact $8 \times 8$ semantic region masks, and an $8 \times 8$ EMA VQ-VAE visual tokenizer ($K=256$).
- **`model/`** — 6-layer, 4-head, `d_model=256` (~4.8M param) temporally causal, spatially parallel next-frame Transformer conditioned on $H=4$ history frames + actions, plus custom `LoRALinear` (`r=8`) with runtime $\alpha$-scaling and batched Base-vs-Post inference.
- **`interp/`** — Offline weight/SVD diff analyzer (relative Frobenius norm, effective rank, subspace alignment), zero-overhead runtime activation/attention/Logit-Lens tracer, and a 100% deterministic grounded English Diff Narrator.
- **`server/`** — FastAPI + WebSocket inference and telemetry engine.
- **`web/`** — 3-pane React/TypeScript/Vite visual workbench (Playable Canvas + Ghost Diff + $\alpha$ slider, Interactive Transformer Layer/Head X-Ray + Logit Lens Strip, Plain-English Weight & Step Narrator).

## Quickstart

### Option A: Train Free on Google Colab (T4 GPU, ~90 seconds — Recommended)

1. Open [notebooks/train_colab.ipynb](https://colab.research.google.com/github/SquareDorito/world-lens/blob/main/notebooks/train_colab.ipynb) in Google Colab (`Runtime` → `Change runtime type` → **T4 GPU** → `Run all`).
2. When `world_lens_bundle.zip` finishes downloading (~16 MB), unpack it locally:
```bash
.venv/bin/python scripts/unpack_colab_bundle.py ~/Downloads/world_lens_bundle.zip
.venv/bin/pytest
```

### Option B: Train Locally

```bash
# 1. Environment setup (Python 3.11 + PyTorch)
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 2. Milestone 1: Collect trajectories & train EMA VQ-VAE
.venv/bin/python -m env.collect
.venv/bin/python -m env.train_vqvae
.venv/bin/python -m env.tokenize_datasets

# 3. Milestone 2: Train base world model
.venv/bin/python -m model.train_base

# 4. Milestone 3: Post-train Low-Gravity LoRA adapter
.venv/bin/python -m model.train_lora
.venv/bin/python -m model.eval_divergence

# 5. Milestone 4: Generate offline weight diff & patch notes
.venv/bin/python -m interp.weight_diff

# 6. Launch the interactive workbench (FastAPI + React/Vite)
bash scripts/run_dev.sh
# Open http://localhost:3106

# 7. Run tests
.venv/bin/pytest
```

See [EXTENSIONS.md](EXTENSIONS.md) for planned optional extensions and future experiments.

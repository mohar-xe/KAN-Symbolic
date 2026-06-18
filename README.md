# KAN Symbolic Regression

> Rediscover physics equations from noisy data with a from-scratch **Kolmogorov–Arnold Network (KAN)**.

![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Built with PyTorch](https://img.shields.io/badge/built%20with-PyTorch-ee4c2c)
![Demo](https://img.shields.io/badge/demo-Streamlit-ff4b4b)

A KAN puts a **learnable function on every edge** instead of a fixed activation on every node.
Train one on a small physics dataset, read the spline curve back off each edge, and match that
curve to a library of math primitives — and the network hands you an interpretable equation
instead of an opaque weight matrix.

```
   noisy (x, y) samples
            │
            ▼
   KAN  [1 → 1 → 1]            cubic B-spline + SiLU residual on every edge
            │
            ▼
   probe each edge over x ∈ [-1.6, 1.6]   →   learned curve  y(x)
            │
            ▼
   match curve to a primitive library     (|Pearson| ≥ 0.88)
            │
            ▼
   printed symbolic equation              e.g.  pendulum → sin
```

## Why KANs

Standard MLPs learn fixed nonlinearities on the nodes and bury the structure in numeric edge
weights, so reading an equation back out is hard. KANs move the nonlinearity **onto the edges**:
each edge is its own small learnable spline. After training you can plot exactly what each edge
does and label it, which is what makes symbolic recovery possible.

## Quickstart

Install dependencies (pinned in both `pyproject.toml` / `uv.lock` and `requirements.txt`):

```bash
uv sync                          # recommended
# or
pip install -r requirements.txt
```

Launch the interactive demo — train and visualize in the browser:

```bash
streamlit run app.py             # or: uv run streamlit run app.py
```

## Usage

```bash
# Train one dataset (writes model_<ds>.pt and loss_<ds>.png to the repo root)
python train.py pendulum         # pendulum | spring | orbital

# Batch evaluation sweeps (writes JSON logs + figures under outputs/<ds>/)
python eval.py --datasets pendulum spring orbital --runs-per-dataset 20

# Smoke tests (print tensor shapes, check gradients flow)
python tests/test_spline.py
python tests/test_kan_layer.py
```

The Streamlit app exposes the knobs that matter: dataset, epochs, spline grid resolution, data
noise, learning rate, and hidden-layer size (keep it at `1` for the cleanest, most readable
edges).

## The model

| File | What it does |
|------|--------------|
| `kan/spline.py` | Cox–de Boor B-spline basis (recursive), cubic by default (`k=3`); a spline over `num_grid` points has `num_grid + k − 1` coefficients. |
| `kan/kan_layer.py` | One learnable spline **per edge** plus a `SiLU` residual; grid is fixed to `linspace(-1, 1, num_grid)` and inputs are clamped into that range. |
| `kan/kan_model.py` | Stacks `KANLayer`s; `get_edge_functions()` probes every edge to recover its learned curve. |
| `kan/symbolic.py` | `FUNCTION_LIBRARY` of primitives + `match_function()` — labels each curve by absolute Pearson correlation. |

Training (`train.py`) uses `KAN([n_in, 1, 1], num_grid=8, k=3)`, Adam (`lr=0.01`), MSE loss,
gradient clipping at `max_norm=1.0`, 500 epochs, batch size 64.

## Datasets

Each generator returns standardized `[N, 1]` tensors so the inputs land inside the spline grid —
this is load-bearing for both training stability and the matcher.

| Dataset | True law | Input range | Noise (σ) |
|---------|----------|-------------|-----------|
| `pendulum` | y = −sin(x) | θ ∈ [−π/2, π/2] | 0.02 |
| `spring`   | y = −k·x  (k = 1.5) | x ∈ [−2, 2] | 0.02 |
| `orbital`  | T = a^(3/2) | a ∈ [0.5, 4.0] | 0.01 |

## How symbolic matching works

After training, every edge is probed over `x ∈ [-1.6, 1.6]` (200 points). Each curve is
normalized and compared against `FUNCTION_LIBRARY` — `sin`, `cos`, `tanh`, polynomials, `√|x|`,
`|x|^1.5`, `exp`, `log`, `σ`, … — using **absolute Pearson correlation**. A match is accepted
above a **0.88** threshold; flat edges (`|y|max < 0.05`) are reported as dead and skipped.

To teach it a new shape, add one entry to `FUNCTION_LIBRARY` as `name → (fn, label)`.

## Results

In the logged runs under `outputs/`, the KAN **fits all three laws closely** — held-out R² is
roughly **0.97+** even with added noise.

The labeling step is more nuanced:

- **Pendulum** (y = −sin x) → recovered as **`sin`**. Its non-monotonic shape is distinctive, so
  correlation matching nails it.
- **Spring / Orbital** (monotonic laws) → the learned edge comes out very smooth, and a sigmoid
  (`σ(x)`) frequently ties or *edges out* the textbook primitive (`x`, `|x|^1.5`) on raw Pearson
  correlation. The top-ranked label therefore varies from run to run.

This is expected: the per-edge `SiLU` residual biases each edge toward smooth S-shapes, and
matching is purely correlation-based, so cleanly distinguishing monotonic primitives is the main
open challenge. Sharpening the library or adding slope/curvature features to the matcher is a
natural next step. `eval.py` records MSE / MAE / R² and the dominant edge per run as JSON under
`outputs/<dataset>/` so you can reproduce and inspect these yourself.

## Project layout

```
kan/            model package — spline basis, KAN layer/model, symbolic matcher
datasets/       pendulum.py, spring.py, orbital.py  (custom.py is an empty placeholder)
train.py        CLI training loop + artifact saving
eval.py         metrics (MSE/MAE/R²), evaluation sweeps, JSON + figure logging
app.py          Streamlit demo (train + visualize in-browser)
visualize.py    plotting helpers (edge functions, prediction vs truth)
tests/          script-style smoke tests
```

## Extending

- **New physics law:** add `datasets/<name>.py` with a `get_data(n_samples, noise)` that returns
  `(X_train, y_train, X_test, y_test, description)` as standardized `[N, 1]` tensors, then wire it
  into the dataset dispatch in `train.py` and `eval.py`. `datasets/custom.py` is reserved for this.
- **New recognizable primitive:** extend `FUNCTION_LIBRARY` in `kan/symbolic.py`.

## Notes

- Artifacts are git-ignored: `model_*.pt`, `loss_*.png`, and everything under `outputs/`.
- `python train.py <dataset>` trains and saves the model + loss curve; symbolic extraction runs in
  `app.py` and `eval.py`.

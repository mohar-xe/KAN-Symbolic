# AGENTS.md — KAN Symbolic Regression

Guidance for AI coding agents working in this repository. Read this before making changes.

## What this project is

A from-scratch **Kolmogorov-Arnold Network (KAN)** implementation that discovers **physics
equations from noisy data**. It trains a KAN on a dataset (pendulum / spring / orbital),
extracts the learned spline function on each edge, and matches those curves to known math
primitives to print a discovered equation. Python 3.12+; installable package named `kan`.

This project is **standalone** — unlike the other repos in this workspace, it is not part of
the knowledge-graph / RAG pipeline.

## Setup & running

Dependencies are pinned in both `pyproject.toml` (+ `uv.lock`) and `requirements.txt`:

```bash
uv sync                         # or: pip install -r requirements.txt
```

```bash
python train.py pendulum        # CLI training: pendulum | spring | orbital
python train.py spring
python train.py orbital
streamlit run app.py            # interactive demo (train + visualize in-browser)
```

`train.py` writes artifacts to the **repo root**: `model_<dataset>.pt` (weights) and
`loss_<dataset>.png` (loss curve). `app.py`/`eval.py` also write run logs under `outputs/`.

## Architecture / layout

```
kan/                 the model package (the real implementation)
  spline.py          Cox–de Boor B-spline basis + spline evaluation
  kan_layer.py       one KAN layer: a learnable spline function per edge
  kan_model.py       KAN (stacks layers); get_edge_functions() samples every edge
  symbolic.py        FUNCTION_LIBRARY + match_function() — Pearson-correlation curve matching
datasets/            pendulum.py, spring.py, orbital.py — data generators (normalized to ~[-1,1])
  custom.py          EMPTY placeholder — add new physics laws here
train.py             CLI training loop + artifact saving
eval.py              compute_metrics (MSE/MAE/R²), plot_losses, evaluation logging
app.py               Streamlit UI
visualize.py         plotting helpers (edge functions, prediction vs truth)
tests/               smoke tests (script-style, print shapes / check grads)
```

## How the "symbolic discovery" works

- A KAN puts a learnable **spline function on each edge** (not a fixed activation on each node).
  `kan/spline.py` builds the B-spline basis; training nudges per-edge coefficients.
- After training, `KAN.get_edge_functions()` probes each edge over an input range to get its
  learned curve.
- `kan/symbolic.py` correlates each curve against `FUNCTION_LIBRARY` (sin, linear, quadratic,
  power, etc.) using **Pearson correlation** and accepts a match above a **0.88** threshold.
  To add a recognizable primitive, extend `FUNCTION_LIBRARY` (a `name → (fn, label)` map).

## Conventions

- New datasets follow the existing pattern: a `get_data()` that returns
  `(X_train, y_train, X_test, y_test, description)` as normalized tensors of shape `[N, 1]`.
  Wire a new dataset into the `if dataset_name == ...` dispatch in `train.py` (and `eval.py`).
- Keep model construction consistent with `train.py`: `KAN([n_in, 1, 1], num_grid=8, k=3)`,
  Adam, MSE loss, gradient clipping at `max_norm=1.0`.
- Normalize generated data into roughly `[-1, 1]` so it falls inside the spline grid — this is
  load-bearing for both training stability and the symbolic matcher.

## Gotchas

- The root `spline.py` is an empty 0-byte stub — the real spline code lives in `kan/spline.py`.
- `eval.py` is a full implementation (metrics, loss plotting, logging), not a placeholder.

## Verification

Tests in `tests/` are **script-style smoke tests** (they print output shapes and check that
gradients flow), not assertion-based unit tests. Run them directly:

```bash
python tests/test_spline.py
python tests/test_kan_layer.py
```

`pytest` is not a declared dependency; if you add real assertion-based tests, add `pytest` to
the dependencies first. For a functional check, `python train.py pendulum` should drive MSE
loss down and report a sensible discovered function (e.g. `sin` for pendulum).

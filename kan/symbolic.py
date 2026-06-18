import numpy as np
import torch
from scipy.stats import pearsonr

FUNCTION_LIBRARY = {
    'linear':    (lambda x: x,                   'x'),
    'quadratic': (lambda x: x**2,                'x²'),
    'cubic':     (lambda x: x**3,                'x³'),
    'sqrt':      (lambda x: np.sqrt(np.abs(x)),  '√|x|'),
    'pow1.5':    (lambda x: np.abs(x)**1.5,      '|x|^1.5'),
    'sin':       (lambda x: np.sin(x * np.pi),   'sin(πx)'),
    'sin_half':  (lambda x: np.sin(x),           'sin(x)'),
    'cos':       (lambda x: np.cos(x),           'cos(x)'),
    'tanh':      (lambda x: np.tanh(x),          'tanh(x)'),
    'tanh2':     (lambda x: np.tanh(2 * x),      'tanh(2x)'),
    'exp':       (lambda x: np.exp(np.clip(x, -5, 5)), 'exp(x)'),
    'log':       (lambda x: np.log(np.abs(x) + 1e-6),  'log|x|'),
    'sigmoid':   (lambda x: 1/(1+np.exp(-x)),    'σ(x)'),
    'identity':  (lambda x: np.ones_like(x),     'constant'),
}

def match_function(x_vals: np.ndarray, y_vals: np.ndarray, threshold=0.88):
    best_r = -1
    best_name = 'unknown'
    best_label = '?'

    y_norm = (y_vals - y_vals.mean()) / (y_vals.std() + 1e-8)

    for name, (fn, label) in FUNCTION_LIBRARY.items():
        try:
            y_candidate = fn(x_vals)
            y_cand_norm = (y_candidate - y_candidate.mean()) / (y_candidate.std() + 1e-8)

            if np.isnan(y_cand_norm).any():
                continue

            r, _ = pearsonr(y_norm, y_cand_norm)
            r = abs(r)

            if r > best_r:
                best_r = r
                best_name = name
                best_label = label
        except Exception:
            continue

    if y_vals.std() < 0.05:
        return 'constant', 1.0, 'const'

    if best_r < threshold:
        return 'unknown', best_r, f'?({best_r:.2f})'

    return best_name, best_r, best_label


def extract_symbolic_equation(model, dataset_name=''):
    print("\n" + "="*60)
    print("SYMBOLIC EQUATION EXTRACTION")
    print("="*60)

    edge_functions = model.get_edge_functions(input_range=(-1.6, 1.6), n_points=200)

    results = {}
    for (l_idx, j, i), (x_vals, y_vals) in sorted(edge_functions.items()):
        if np.abs(y_vals).max() < 0.05:
            print(f"  Layer {l_idx} | Edge ({i} → {j}): [dead edge, skipped]")
            continue
        name, r, label = match_function(x_vals, y_vals)
        results[(l_idx, j, i)] = {
            'function': label,
            'correlation': r,
            'x': x_vals,
            'y': y_vals
        }
        print(f"  Layer {l_idx} | Edge ({i} → {j}): {label:15s}  [r={r:.4f}]")

    print("="*60)
    return results
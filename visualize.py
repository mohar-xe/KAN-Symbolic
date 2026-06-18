import matplotlib.pyplot as plt


def plot_edge_functions(results, title="Learned Edge Functions"):
    n_edges = len(results)
    cols = min(4, n_edges) if n_edges else 1
    rows = (n_edges + cols - 1) // cols if n_edges else 1

    fig = plt.figure(figsize=(4 * cols, 3 * rows))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    for idx, ((l, j, i), info) in enumerate(sorted(results.items())):
        ax = fig.add_subplot(rows, cols, idx + 1)

        corr = info.get("correlation", 0.0)
        if corr > 0.98:
            color = "steelblue"
        elif corr > 0.90:
            color = "orange"
        else:
            color = "red"

        ax.plot(info["x"], info["y"], color=color, linewidth=2)
        ax.set_title(
            f"L{l}: {i}->{j}\n{info['function']} (r={corr:.3f})",
            fontsize=9,
        )
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.tick_params(labelsize=7)

    plt.tight_layout()
    return fig


def plot_prediction_vs_truth(model, X_test, y_test, description):
    import torch

    model.eval()
    with torch.no_grad():
        preds = model(X_test).numpy().flatten()
    truth = y_test.numpy().flatten()

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(truth, preds, alpha=0.4, s=10, color="steelblue")
    lim = max(abs(truth).max(), abs(preds).max())
    ax.plot([-lim, lim], [-lim, lim], "r--", linewidth=1.5, label="Perfect fit")
    ax.set_xlabel("Ground Truth")
    ax.set_ylabel("KAN Prediction")
    ax.set_title(f"Predictions vs Truth\n{description}")
    ax.legend()
    ax.set_aspect("equal")
    plt.tight_layout()
    return fig

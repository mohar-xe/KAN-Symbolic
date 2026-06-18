import json
import random
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset

from kan.kan_model import KAN
from visualize import plot_edge_functions, plot_prediction_vs_truth


def compute_metrics(model, X_test, y_test):
	model.eval()
	with torch.no_grad():
		preds = model(X_test)

	mse = torch.mean((preds - y_test) ** 2).item()
	mae = torch.mean(torch.abs(preds - y_test)).item()
	y_mean = torch.mean(y_test)
	ss_tot = torch.sum((y_test - y_mean) ** 2)
	ss_res = torch.sum((y_test - preds) ** 2)
	r2 = 1.0 - (ss_res / ss_tot).item() if ss_tot.item() != 0 else float("nan")

	return {"mse": mse, "mae": mae, "r2": r2}


def plot_losses(train_losses, test_losses, description):
	fig, ax = plt.subplots(figsize=(5, 3))
	ax.plot(train_losses, label="Train", alpha=0.8)
	ax.plot(test_losses, label="Test", alpha=0.8)
	ax.set_yscale("log")
	ax.set_xlabel("Epoch")
	ax.set_ylabel("MSE loss")
	ax.set_title(f"Training Loss\n{description}")
	ax.legend()
	ax.grid(True, alpha=0.3)
	plt.tight_layout()
	return fig


def get_dataset_loader(dataset_name):
	if dataset_name == "pendulum":
		from datasets.pendulum import get_data
	elif dataset_name == "spring":
		from datasets.spring import get_data
	elif dataset_name == "orbital":
		from datasets.orbital import get_data
	else:
		raise ValueError(f"Unknown dataset: {dataset_name}")
	return get_data


def train_model(*, dataset_name, epochs, lr, batch_size, num_grid, k, noise, hidden_size):
	get_data = get_dataset_loader(dataset_name)
	X_train, y_train, X_test, y_test, description = get_data(noise=noise)

	n_in = X_train.shape[1]
	model = KAN([n_in, hidden_size, 1], num_grid=num_grid, k=k)
	optimizer = torch.optim.Adam(model.parameters(), lr=lr)
	loss_fn = torch.nn.MSELoss()

	loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)

	train_losses = []
	test_losses = []

	for _ in range(epochs):
		model.train()
		batch_losses = []
		for xb, yb in loader:
			optimizer.zero_grad()
			pred = model(xb)
			loss = loss_fn(pred, yb)
			loss.backward()
			torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
			optimizer.step()
			batch_losses.append(loss.item())

		model.eval()
		with torch.no_grad():
			test_loss = loss_fn(model(X_test), y_test).item()

		epoch_loss = sum(batch_losses) / len(batch_losses)
		train_losses.append(epoch_loss)
		test_losses.append(test_loss)

	return model, X_test, y_test, description, train_losses, test_losses


def log_evaluation(
	*,
	dataset_name,
	description,
	model,
	results,
	train_losses,
	test_losses,
	X_test,
	y_test,
	config,
	output_root="outputs",
	figures=None,
):
	def to_float(value):
		if value is None:
			return None
		try:
			return float(value)
		except (TypeError, ValueError):
			return None

	timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
	run_id = f"{dataset_name}_{timestamp}"
	output_dir = Path(output_root) / dataset_name
	figures_dir = output_dir / "figures"
	figures_dir.mkdir(parents=True, exist_ok=True)

	metrics = compute_metrics(model, X_test, y_test)
	figures = figures or {}

	fig_loss = figures.get("loss") or plot_losses(train_losses, test_losses, description)
	fig_pred = figures.get("prediction") or plot_prediction_vs_truth(model, X_test, y_test, description)
	fig_edges = figures.get("edges") or plot_edge_functions(results, title=f"Edge Functions - {description}")

	loss_path = figures_dir / f"loss_{run_id}.png"
	pred_path = figures_dir / f"prediction_vs_truth_{run_id}.png"
	edges_path = figures_dir / f"edge_functions_{run_id}.png"

	fig_loss.savefig(loss_path, dpi=150)
	fig_pred.savefig(pred_path, dpi=150)
	fig_edges.savefig(edges_path, dpi=150)

	plt.close(fig_loss)
	plt.close(fig_pred)
	plt.close(fig_edges)

	edges = []
	for (l, j, i), info in sorted(results.items()):
		edges.append(
			{
				"layer": l,
				"input": i,
				"neuron": j,
				"function": info.get("function"),
				"correlation": to_float(info.get("correlation")),
			}
		)

	dominant_edge = None
	if results:
		(d_l, d_j, d_i), d_info = max(
			results.items(),
			key=lambda kv: kv[1].get("correlation", 0.0),
		)
		dominant_edge = {
			"layer": d_l,
			"input": d_i,
			"neuron": d_j,
			"function": d_info.get("function"),
			"correlation": to_float(d_info.get("correlation")),
		}

	log = {
		"run": {"id": run_id, "timestamp_utc": timestamp},
		"dataset": {
			"name": dataset_name,
			"description": description,
			"test_size": int(X_test.shape[0]),
		},
		"model": {
			"architecture": [int(X_test.shape[1]), int(config.get("hidden_size")), 1],
			"num_grid": int(config.get("num_grid")),
			"k": int(config.get("k", 3)),
		},
		"training": {
			"epochs": int(config.get("epochs")),
			"learning_rate": float(config.get("lr")),
			"batch_size": int(config.get("batch_size")),
			"noise": float(config.get("noise")),
			"losses": {
				"train": [float(v) for v in train_losses],
				"test": [float(v) for v in test_losses],
			},
			"final": {
				"train": float(train_losses[-1]) if train_losses else None,
				"test": float(test_losses[-1]) if test_losses else None,
			},
		},
		"metrics": metrics,
		"symbolic": {"dominant_edge": dominant_edge, "edges": edges},
		"artifacts": {
			"loss_plot": str(loss_path.relative_to(output_dir)),
			"prediction_plot": str(pred_path.relative_to(output_dir)),
			"edge_plot": str(edges_path.relative_to(output_dir)),
		},
	}

	log_path = output_dir / f"eval_{run_id}.json"
	log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
	write_dataset_summary(output_dir)

	return output_dir


def is_correct_formula(*, dataset_name, dominant_function):
	if not dominant_function:
		return False

	fn = dominant_function.lower()
	if dataset_name == "pendulum":
		return "sin" in fn
	if dataset_name == "spring":
		return "linear" in fn or fn in {"x", "-x"}
	if dataset_name == "orbital":
		return "x^1.5" in fn or "x^3/2" in fn or "x^(3/2)" in fn

	return False


def write_dataset_summary(output_dir):
	dataset_name = output_dir.name
	log_files = sorted(output_dir.glob("eval_*.json"))
	if not log_files:
		return

	rows = []
	for log_file in log_files:
		data = json.loads(log_file.read_text(encoding="utf-8"))
		dominant = data.get("symbolic", {}).get("dominant_edge", {})
		dominant_fn = dominant.get("function")
		rows.append(
			{
				"id": data.get("run", {}).get("id"),
				"epochs": data.get("training", {}).get("epochs"),
				"learning_rate": data.get("training", {}).get("learning_rate"),
				"noise": data.get("training", {}).get("noise"),
				"metrics": data.get("metrics", {}),
				"architecture": data.get("model", {}).get("architecture"),
				"dominant_function": dominant_fn,
				"correct_formula": is_correct_formula(
					dataset_name=dataset_name,
					dominant_function=dominant_fn,
				),
			}
		)

	md_lines = [
		f"# Eval Summary: {dataset_name}",
		"",
		"| run_id | epochs | learning_rate | noise | mse | mae | r2 | architecture | dominant_function | correct_formula |",
		"| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
	]

	for row in rows:
		metrics = row["metrics"] or {}
		arch = row["architecture"]
		arch_str = "-" if not arch else "x".join(str(v) for v in arch)
		md_lines.append(
			"| {id} | {epochs} | {learning_rate:.6f} | {noise:.2f} | {mse:.6f} | {mae:.6f} | {r2:.6f} | {arch} | {fn} | {correct} |".format(
				id=row["id"],
				epochs=row["epochs"],
				learning_rate=float(row["learning_rate"]),
				noise=float(row["noise"]),
				mse=float(metrics.get("mse", float("nan"))),
				mae=float(metrics.get("mae", float("nan"))),
				r2=float(metrics.get("r2", float("nan"))),
				arch=arch_str,
				fn=row["dominant_function"] or "-",
				correct="yes" if row["correct_formula"] else "no",
			)
		)

	summary_path = output_dir / "summary.md"
	summary_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def build_config_pool(*, base_config, random_config_count, noise_values):
	configs = []

	for _ in range(random_config_count):
		configs.append(
			{
				"epochs": random.choice([100, 250, 500, 750, 1000]),
				"num_grid": random.choice([4, 6, 8, 12, 16]),
				"noise": None,
				"lr": random.choice([0.001, 0.005, 0.01, 0.02, 0.05]),
				"hidden_size": random.choice([1, 2, 3, 5]),
				"k": 3,
				"batch_size": 64,
			}
		)

	noise_cycle = noise_values[:]
	while len(noise_cycle) < random_config_count * 2:
		noise_cycle += noise_values

	configs = [base_config.copy() for _ in range(random_config_count)] + configs
	for idx, config in enumerate(configs):
		config["noise"] = noise_cycle[idx]

	return configs


def run_automated_evals(
	*,
	datasets,
	runs_per_dataset,
	base_config,
	output_root,
):
	noise_values = [round(i / 100, 2) for i in range(2, 21)]
	random_half = runs_per_dataset // 2
	config_pool = build_config_pool(
		base_config=base_config,
		random_config_count=random_half,
		noise_values=noise_values,
	)

	if runs_per_dataset != len(config_pool):
		if runs_per_dataset < len(config_pool):
			config_pool = config_pool[:runs_per_dataset]
		else:
			while len(config_pool) < runs_per_dataset:
				config_pool += config_pool
			config_pool = config_pool[:runs_per_dataset]

	for dataset_name in datasets:
		for config in config_pool:
			model, X_test, y_test, description, train_losses, test_losses = train_model(
				dataset_name=dataset_name,
				epochs=config["epochs"],
				lr=config["lr"],
				batch_size=config["batch_size"],
				num_grid=config["num_grid"],
				k=config["k"],
				noise=config["noise"],
				hidden_size=config["hidden_size"],
			)

			from kan.symbolic import extract_symbolic_equation

			results = extract_symbolic_equation(model)
			log_evaluation(
				dataset_name=dataset_name,
				description=description,
				model=model,
				results=results,
				train_losses=train_losses,
				test_losses=test_losses,
				X_test=X_test,
				y_test=y_test,
				config=config,
				output_root=output_root,
			)


def main():
	import argparse

	parser = argparse.ArgumentParser(description="Run automated KAN evals.")
	parser.add_argument(
		"--datasets",
		nargs="+",
		default=["pendulum", "spring", "orbital"],
		help="Datasets to evaluate.",
	)
	parser.add_argument(
		"--runs-per-dataset",
		type=int,
		default=20,
		help="Number of runs per dataset.",
	)
	parser.add_argument("--output-root", default="outputs", help="Output directory.")
	parser.add_argument("--epochs", type=int, default=250)
	parser.add_argument("--lr", type=float, default=0.001)
	parser.add_argument("--num-grid", type=int, default=4)
	parser.add_argument("--hidden-size", type=int, default=1)
	parser.add_argument("--k", type=int, default=3)
	parser.add_argument("--batch-size", type=int, default=64)
	parser.add_argument("--seed", type=int, default=None)

	args = parser.parse_args()

	if args.seed is not None:
		random.seed(args.seed)
		torch.manual_seed(args.seed)

	base_config = {
		"epochs": args.epochs,
		"num_grid": args.num_grid,
		"noise": 0.02,
		"lr": args.lr,
		"hidden_size": args.hidden_size,
		"k": args.k,
		"batch_size": args.batch_size,
	}

	run_automated_evals(
		datasets=args.datasets,
		runs_per_dataset=args.runs_per_dataset,
		base_config=base_config,
		output_root=args.output_root,
	)


if __name__ == "__main__":
	main()

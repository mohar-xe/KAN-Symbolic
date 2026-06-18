import matplotlib.pyplot as plt
import streamlit as st
import torch

from kan.kan_model import KAN
from kan.symbolic import extract_symbolic_equation
from eval import log_evaluation
from visualize import plot_edge_functions, plot_prediction_vs_truth


st.set_page_config(
	page_title="KAN Symbolic Regression",
	page_icon="K",
	layout="wide",
)

st.title("KAN Symbolic Regression")
st.markdown(
	"""
A Kolmogorov-Arnold Network trained to discover equations from noisy data.
The model learns a spline function on each edge and we match those shapes
to known mathematical primitives.
"""
)

with st.sidebar:
	st.header("Configuration")

	dataset_name = st.selectbox(
		"Dataset",
		["pendulum", "spring", "orbital"],
	)

	epochs = st.slider("Training epochs", 100, 1000, 500, 50)
	num_grid = st.slider("Grid points (spline resolution)", 4, 16, 8)
	noise = st.slider("Data noise", 0.0, 0.2, 0.02, 0.01)
	lr = st.select_slider("Learning rate", [0.001, 0.005, 0.01, 0.02, 0.05], value=0.01)
	hidden_size = st.select_slider(
		"Hidden layer size",
		options=[1, 2, 3, 5],
		value=1,
		help="Smaller = more interpretable edges. Use 1 for clean equation extraction.",
	)

	run_btn = st.button("Train and discover", type="primary", use_container_width=True)

true_equations = {
	"pendulum": r"$y = -\sin(x)$",
	"spring": r"$y = -k \cdot x$",
	"orbital": r"$y = x^{3/2}$",
}

st.info(f"True underlying law: {true_equations[dataset_name]}")

if run_btn:
	with st.spinner("Training KAN..."):
		progress_bar = st.progress(0)
		status_text = st.empty()

		if dataset_name == "pendulum":
			from datasets.pendulum import get_data
		elif dataset_name == "spring":
			from datasets.spring import get_data
		else:
			from datasets.orbital import get_data

		X_train, y_train, X_test, y_test, description = get_data(noise=noise)
		n_in = X_train.shape[1]

		model = KAN([n_in, hidden_size, 1], num_grid=num_grid, k=3)
		optimizer = torch.optim.Adam(model.parameters(), lr=lr)
		loss_fn = torch.nn.MSELoss()

		from torch.utils.data import TensorDataset, DataLoader

		loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)

		train_losses = []
		test_losses = []

		for epoch in range(epochs):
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

			if epoch % 10 == 0:
				progress_bar.progress(epoch / epochs)
				status_text.text(f"Epoch {epoch}/{epochs} - Loss: {epoch_loss:.5f}")

		progress_bar.progress(1.0)
		status_text.text("Training complete")

	st.success(f"Training complete. Final test loss: {test_losses[-1]:.6f}")

	results = extract_symbolic_equation(model)

	dominant = max(results.items(), key=lambda kv: kv[1]["correlation"])
	(l, j, i), info = dominant
	st.markdown(
		f"""
### KAN discovered
Dominant edge function: `{info['function']}` with r = {info['correlation']:.4f}.

Edge from input {i} to neuron {j} in layer {l} best matches `{info['function']}`.
"""
	)

	col1, col2 = st.columns(2)

	with col1:
		st.subheader("Training loss")
		fig_loss, ax = plt.subplots(figsize=(5, 3))
		ax.plot(train_losses, label="Train", alpha=0.8)
		ax.plot(test_losses, label="Test", alpha=0.8)
		ax.set_yscale("log")
		ax.set_xlabel("Epoch")
		ax.set_ylabel("MSE loss")
		ax.legend()
		ax.grid(True, alpha=0.3)
		plt.tight_layout()
		st.pyplot(fig_loss)

	with col2:
		st.subheader("Prediction accuracy")
		fig_pred = plot_prediction_vs_truth(model, X_test, y_test, description)
		st.pyplot(fig_pred)

	st.subheader("Learned edge functions")
	fig_edges = plot_edge_functions(results, title=f"Edge Functions - {description}")
	st.pyplot(fig_edges)

	log_evaluation(
		dataset_name=dataset_name,
		description=description,
		model=model,
		results=results,
		train_losses=train_losses,
		test_losses=test_losses,
		X_test=X_test,
		y_test=y_test,
		config={
			"epochs": epochs,
			"num_grid": num_grid,
			"noise": noise,
			"lr": lr,
			"hidden_size": hidden_size,
			"k": 3,
			"batch_size": 64,
		},
		figures={
			"loss": fig_loss,
			"prediction": fig_pred,
			"edges": fig_edges,
		},
	)

	st.caption(
		"Color code: blue = high match (r > 0.98), orange = decent (r > 0.90), red = uncertain."
	)
else:
	st.markdown(
		"""
## How to use
1. Select a dataset in the sidebar.
2. Adjust training parameters.
3. Click Train and discover.

The app trains a KAN, extracts spline edge functions, and matches them to a
small library of primitives such as sin, x^2, and x^3.
"""
	)

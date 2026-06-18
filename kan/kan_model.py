import torch
import torch.nn as nn
from .kan_layer import KANLayer

class KAN(nn.Module):
    def __init__(self, layer_sizes: list, num_grid: int = 5, k: int = 3):
        super().__init__()
        self.layers = nn.ModuleList([
            KANLayer(layer_sizes[i], layer_sizes[i+1], num_grid, k)
            for i in range(len(layer_sizes) - 1)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def get_edge_functions(self, input_range=(-1, 1), n_points=100):
        edge_functions = {}
        x_probe = torch.linspace(input_range[0], input_range[1], n_points)

        for l_idx, layer in enumerate(self.layers):
            for i in range(layer.n_in):
                for j in range(layer.n_out):
                    from .spline import b_spline_basis
                    B = b_spline_basis(x_probe, layer.grid, layer.k)
                    y_probe = B @ layer.coeffs[j, i]
                    edge_functions[(l_idx, j, i)] = (
                        x_probe.detach().numpy(),
                        y_probe.detach().numpy()
                    )
        return edge_functions
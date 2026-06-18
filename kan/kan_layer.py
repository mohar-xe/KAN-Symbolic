import torch
import torch.nn as nn
from .spline import b_spline_basis

class KANLayer(nn.Module):
    def __init__(self, n_in: int, n_out: int, num_grid: int = 5, k: int = 3):
        super().__init__()
        self.n_in = n_in
        self.n_out = n_out
        self.num_grid = num_grid
        self.k = k

        num_coeffs = num_grid + k - 1

        self.coeffs = nn.Parameter(torch.randn(n_out, n_in, num_coeffs) * 0.1)

        self.register_buffer('grid', torch.linspace(-1, 1, num_grid))

        self.residual_weight = nn.Parameter(torch.ones(n_out, n_in) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]

        x_clamped = x.clamp(self.grid[0], self.grid[-1])

        basis_list = []
        for i in range(self.n_in):
            B = b_spline_basis(x_clamped[:, i], self.grid, self.k)
            basis_list.append(B)
        basis_all = torch.stack(basis_list, dim=1)

        spline_out = torch.einsum('jic,bic->bji', self.coeffs, basis_all)

        silu = x * torch.sigmoid(x)
        residual = torch.einsum('ji,bi->bji', self.residual_weight, silu)

        combined = spline_out + residual
        output = combined.sum(dim=2)

        return output
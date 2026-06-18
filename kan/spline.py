import torch

def b_spline_basis(x: torch.Tensor, grid: torch.Tensor, k: int = 3) -> torch.Tensor:
    h = grid[1] - grid[0]
    extended_grid = torch.cat([
        grid[0] - h * torch.arange(k, 0, -1, device=grid.device),
        grid,
        grid[-1] + h * torch.arange(1, k + 1, device=grid.device)
    ])

    x = x.unsqueeze(1)
    B = ((x >= extended_grid[:-1]) & (x < extended_grid[1:])).float()

    for order in range(1, k + 1):
        denom_left = extended_grid[order:-1] - extended_grid[:-order-1]
        denom_left = torch.where(denom_left == 0, torch.ones_like(denom_left), denom_left)
        left = (x - extended_grid[:-order-1]) / denom_left * B[:, :-1]

        denom_right = extended_grid[order + 1:] - extended_grid[1:-order]
        denom_right = torch.where(denom_right == 0, torch.ones_like(denom_right), denom_right)
        right = (extended_grid[order + 1:] - x) / denom_right * B[:, 1:]

        B = left + right

    return B

def spline_evaluate(x: torch.Tensor, grid: torch.Tensor, coeffs: torch.Tensor, k: int = 3) -> torch.Tensor:
    B = b_spline_basis(x, grid, k)
    return B @ coeffs
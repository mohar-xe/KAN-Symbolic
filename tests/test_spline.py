import torch
from kan.spline import b_spline_basis, spline_evaluate

grid = torch.linspace(-1, 1, 8)
x = torch.linspace(-1, 1, 50)

# How many basis functions do we get?
B = b_spline_basis(x, grid, k=3)
print("Basis shape:", B.shape)  # Should be (50, 10) — 8 grid pts + 3 - 1

# Try evaluating with random coefficients
coeffs = torch.randn(B.shape[1])
out = spline_evaluate(x, grid, coeffs)
print("Output shape:", out.shape)  # Should be (50,)
print("No NaNs:", not torch.isnan(out).any())  # Should be True
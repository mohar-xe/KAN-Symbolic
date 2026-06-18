import torch
from kan.kan_layer import KANLayer

layer = KANLayer(n_in=2, n_out=3, num_grid=5)
x = torch.randn(16, 2)  # batch of 16, 2 input features
y = layer(x)
print("Output shape:", y.shape)  # Should be (16, 3)

# Test gradient flows
loss = y.sum()
loss.backward()
print("Gradient on coeffs:", layer.coeffs.grad.shape)  # Should be (3, 2, 7)
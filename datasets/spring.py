import numpy as np
import torch

def get_data(n_samples=500, noise=0.02):

    x = np.random.uniform(-2, 2, n_samples)
    k = 1.5
    y = -k * x + np.random.normal(0, noise, n_samples)

    x_std = x.std()
    y_std = y.std()
    x_n = x / x_std
    y_n = y / y_std

    split = int(0.8 * n_samples)
    X_train = torch.tensor(x_n[:split], dtype=torch.float32).unsqueeze(1)
    y_train = torch.tensor(y_n[:split], dtype=torch.float32).unsqueeze(1)
    X_test  = torch.tensor(x_n[split:], dtype=torch.float32).unsqueeze(1)
    y_test  = torch.tensor(y_n[split:], dtype=torch.float32).unsqueeze(1)

    return X_train, y_train, X_test, y_test, "Hooke's Law: y = -k·x"
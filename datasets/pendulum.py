import numpy as np
import torch

def get_data(n_samples=500, noise=0.02):
    theta = np.random.uniform(-np.pi/2, np.pi/2, n_samples)
    y = -np.sin(theta) + np.random.normal(0, noise, n_samples)

    x_mean, x_std = theta.mean(), theta.std()
    y_mean, y_std = y.mean(), y.std()
    theta_n = (theta - x_mean) / x_std
    y_n = (y - y_mean) / y_std

    split = int(0.8 * n_samples)
    X_train = torch.tensor(theta_n[:split], dtype=torch.float32).unsqueeze(1)
    y_train = torch.tensor(y_n[:split], dtype=torch.float32).unsqueeze(1)
    X_test  = torch.tensor(theta_n[split:], dtype=torch.float32).unsqueeze(1)
    y_test  = torch.tensor(y_n[split:], dtype=torch.float32).unsqueeze(1)

    return X_train, y_train, X_test, y_test, "Pendulum: y = -sin(x)"
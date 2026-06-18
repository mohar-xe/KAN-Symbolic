import numpy as np
import torch

def get_data(n_samples=500, noise=0.01):

    a = np.random.uniform(0.5, 4.0, n_samples)
    T = a ** 1.5 + np.random.normal(0, noise, n_samples)

    a_n = (a - a.mean()) / a.std()
    T_n = (T - T.mean()) / T.std()

    split = int(0.8 * n_samples)
    X_train = torch.tensor(a_n[:split], dtype=torch.float32).unsqueeze(1)
    y_train = torch.tensor(T_n[:split], dtype=torch.float32).unsqueeze(1)
    X_test  = torch.tensor(a_n[split:], dtype=torch.float32).unsqueeze(1)
    y_test  = torch.tensor(T_n[split:], dtype=torch.float32).unsqueeze(1)

    return X_train, y_train, X_test, y_test, "Kepler's 3rd Law: T = a^(3/2)"
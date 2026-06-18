import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from kan.kan_model import KAN
import matplotlib.pyplot as plt

def train(dataset_name='pendulum', epochs=500, lr=0.01, batch_size=64):
    if dataset_name == 'pendulum':
        from datasets.pendulum import get_data
    elif dataset_name == 'spring':
        from datasets.spring import get_data
    elif dataset_name == 'orbital':
        from datasets.orbital import get_data
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    X_train, y_train, X_test, y_test, description = get_data()
    print(f"\nDataset: {description}")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    n_in = X_train.shape[1]

    model = KAN([n_in, 1, 1], num_grid=8, k=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)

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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            test_pred = model(X_test)
            test_loss = loss_fn(test_pred, y_test).item()

        epoch_loss = sum(batch_losses) / len(batch_losses)
        train_losses.append(epoch_loss)
        test_losses.append(test_loss)

        if epoch % 50 == 0:
            print(f"Epoch {epoch:4d} | Train Loss: {epoch_loss:.6f} | Test Loss: {test_loss:.6f}")

    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label='Train')
    plt.plot(test_losses, label='Test')
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss (log scale)')
    plt.title(f'Training: {description}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'loss_{dataset_name}.png', dpi=100)
    plt.show()

    torch.save(model.state_dict(), f'model_{dataset_name}.pt')
    print(f"\nModel saved to model_{dataset_name}.pt")

    return model, description

if __name__ == '__main__':
    import sys
    dataset = sys.argv[1] if len(sys.argv) > 1 else 'pendulum'
    train(dataset)
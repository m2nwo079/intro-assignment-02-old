import copy
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from src.gru import GRUModel


def train_gru(X_train, y_train, X_val, y_val, seed, epochs=20, patience=5):
    
    X_train_tensor = torch.from_numpy(X_train).float()
    y_train_tensor = torch.from_numpy(y_train).float()
    X_val_tensor = torch.from_numpy(X_val).float()
    y_val_tensor = torch.from_numpy(y_val).float()

    train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_tensor, y_val_tensor), batch_size=64)

    torch.manual_seed(seed)
    model = GRUModel(input_size=X_train.shape[2], hidden_size=64, H=y_train.shape[1])

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(X_batch)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                val_loss += criterion(model(X_batch), y_batch).item() * len(X_batch)

        train_losses.append(train_loss / len(X_train))
        val_losses.append(val_loss / len(X_val))

        if val_losses[-1] < best_val_loss:
            best_val_loss = val_losses[-1]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

        if epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)

    return model, train_losses, val_losses
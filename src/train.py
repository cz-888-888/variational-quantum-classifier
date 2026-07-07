"""Shared training loop — identical for the VQC and the classical baselines.

Every model maps (B, d) features to (B,) logits, is trained with Adam on
BCEWithLogitsLoss, and is evaluated by thresholding the logit at 0
(equivalently, sigmoid(logit) at 0.5).
"""

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch. PennyLane's TorchLayer draws its initial
    weights from torch's RNG, so this also fixes the circuit initialisation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(
    model: torch.nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 60,
    lr: float = 0.05,
    batch_size: int = 32,
    verbose: bool = False,
    optimizer_fn=None,
):
    """Train in place; returns the per-epoch mean training loss.

    optimizer_fn: callable mapping model.parameters() to a torch optimizer.
    Defaults to Adam(lr); exp2 passes alternatives to compare optimizers on
    an otherwise identical run.
    """
    X = torch.from_numpy(X_train)
    y = torch.from_numpy(y_train)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X, y), batch_size=batch_size, shuffle=True
    )
    if optimizer_fn is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        optimizer = optimizer_fn(model.parameters())
    loss_fn = torch.nn.BCEWithLogitsLoss()

    history = []
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
        epoch_loss /= len(X)
        history.append(epoch_loss)
        if verbose and (epoch + 1) % 10 == 0:
            print(f"  epoch {epoch + 1:3d}/{epochs}  loss {epoch_loss:.4f}")
    return history


@torch.no_grad()
def accuracy(model: torch.nn.Module, X: np.ndarray, y: np.ndarray) -> float:
    model.eval()
    logits = model(torch.from_numpy(X))
    preds = (logits > 0).float().numpy()
    return float((preds == y).mean())

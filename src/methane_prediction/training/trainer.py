"""Training loop with validation, early stopping and best-epoch restoration."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int = 0  # 1-based

    @property
    def epochs_run(self) -> int:
        return len(self.train_loss)


def _loader(
    X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int
) -> DataLoader[tuple[torch.Tensor, ...]]:
    dataset = TensorDataset(
        torch.as_tensor(X, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32),
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def _mean_loss(
    model: torch.nn.Module,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    loss_fn: torch.nn.Module,
    device: str,
) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.inference_mode():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb).view(-1), yb)
            total += loss.item() * len(xb)
            count += len(xb)
    return total / max(count, 1)


def train_model(
    model: torch.nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    epochs: int = 30,
    lr: float = 1e-3,
    batch_size: int = 128,
    patience: int = 5,
    seed: int = 42,
    device: str | None = None,
) -> TrainingHistory:
    """Train ``model`` in place and leave it on CPU, in eval mode, at its best-validation epoch."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_loader = _loader(X_train, y_train, batch_size, shuffle=True, seed=seed)
    val_loader = _loader(X_val, y_val, batch_size, shuffle=False, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] = {}
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb).view(-1), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item() * len(xb)
            seen += len(xb)

        train_loss = running / max(seen, 1)
        val_loss = _mean_loss(model, val_loader, loss_fn, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        logger.info("epoch %d/%d train_mse=%.5f val_mse=%.5f", epoch, epochs, train_loss, val_loss)

        if val_loss < best_val:
            best_val, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                logger.info("early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
                break

    model.load_state_dict(best_state)
    model.to("cpu")
    model.eval()
    return TrainingHistory(train_losses, val_losses, best_epoch)

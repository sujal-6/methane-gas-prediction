"""Plot helpers. Pass ``save_path`` to write a file instead of opening a window."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _finish(save_path: str | Path | None) -> None:
    plt.tight_layout()
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Predicted vs Actual Methane",
    save_path: str | Path | None = None,
) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(y_true, label="Actual")
    plt.plot(y_pred, label="Predicted")
    plt.xlabel("Sample")
    plt.ylabel("Methane (m³)")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    _finish(save_path)


def plot_error_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str | Path | None = None,
) -> None:
    errors = np.asarray(y_true) - np.asarray(y_pred)
    plt.figure(figsize=(6, 4))
    plt.hist(errors, bins=30)
    plt.title("Prediction Error Distribution")
    plt.xlabel("Error")
    plt.ylabel("Frequency")
    plt.grid(True)
    _finish(save_path)

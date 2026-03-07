from __future__ import annotations

import numpy as np
import torch


class MethanePredictor:
    """Runs a trained network on already-preprocessed windows."""

    def __init__(self, model: torch.nn.Module, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model.eval()

    def predict_batch(self, windows: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        """windows: (N, T, F) -> (N,) predictions in the model's (scaled) target space."""
        if windows.ndim != 3:
            raise ValueError(f"expected (N, T, F) windows, got shape {windows.shape}")
        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(windows), batch_size):
                chunk = torch.from_numpy(
                    np.array(windows[start : start + batch_size], dtype=np.float32)
                )
                outputs.append(self.model(chunk.to(self.device)).view(-1).cpu().numpy())
        return np.concatenate(outputs) if outputs else np.empty(0, dtype=np.float32)

    def predict(self, sequence: np.ndarray) -> float:
        """sequence: (T, F) for a single window."""
        return float(self.predict_batch(sequence[None, ...])[0])

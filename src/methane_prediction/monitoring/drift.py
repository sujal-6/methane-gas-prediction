"""Two-sample Kolmogorov-Smirnov drift checks."""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp


def data_drift(
    reference: np.ndarray, current: np.ndarray, alpha: float = 0.05
) -> dict[str, dict[str, float | bool]]:
    """Per-feature drift test. Both arrays have shape (n_samples, n_features)."""
    drift_features: dict[str, dict[str, float | bool]] = {}
    for i in range(reference.shape[1]):
        _, p_value = ks_2samp(reference[:, i], current[:, i])
        drift_features[f"feature_{i}"] = {
            "p_value": float(p_value),
            "drift_detected": bool(p_value < alpha),
        }
    return drift_features


def prediction_drift(
    y_ref: np.ndarray, y_curr: np.ndarray, alpha: float = 0.05
) -> dict[str, float | bool]:
    _, p_value = ks_2samp(y_ref, y_curr)
    return {"p_value": float(p_value), "drift_detected": bool(p_value < alpha)}

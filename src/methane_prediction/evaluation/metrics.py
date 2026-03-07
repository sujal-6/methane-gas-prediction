"""Regression metrics that stay finite when the target contains exact zeros."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

_EPS = 1e-12


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE, R2 plus WAPE and SMAPE (fractions, not percentages).

    The original MAPE divided by ``y_true`` and returned ``inf`` as soon as one target was 0.
    WAPE (sum |error| / sum |actual|) and SMAPE are well-defined in that case.
    """
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError(f"shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    abs_err = np.abs(yt - yp)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "MAE": float(mean_absolute_error(yt, yp)),
        "R2": float(r2_score(yt, yp)),
        "WAPE": float(abs_err.sum() / max(float(np.abs(yt).sum()), _EPS)),
        "SMAPE": float(np.mean(2.0 * abs_err / (np.abs(yt) + np.abs(yp) + _EPS))),
    }

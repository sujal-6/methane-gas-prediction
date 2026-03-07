"""Sliding-window construction. One series = one (Crop, Run_ID) experiment ordered by Day."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from methane_prediction.constants import DAY, SERIES_KEYS
from methane_prediction.exceptions import DataValidationError


@dataclass(frozen=True)
class Windows:
    """Supervised samples: ``X[i]`` is a window, ``y[i]`` the target on the following day."""

    X: np.ndarray  # (N, window, n_features) float32
    y: np.ndarray  # (N,) float32
    groups: np.ndarray  # (N,) int64, series id of every window


def make_windows(
    df: pd.DataFrame,
    *,
    window: int,
    features: Sequence[str],
    target: str,
    series_keys: Sequence[str] = SERIES_KEYS,
    order_col: str = DAY,
) -> Windows:
    """Build windows that never cross a series boundary.

    Rows are stably sorted by ``series_keys`` then ``order_col``, so the result is
    deterministic regardless of the input row order.
    """
    if window < 1:
        raise DataValidationError("window must be >= 1")
    needed = {*features, target, order_col, *series_keys}
    missing = sorted(needed - set(df.columns))
    if missing:
        raise DataValidationError(f"Missing columns for windowing: {missing}")

    ordered = df.sort_values([*series_keys, order_col], kind="stable")
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    gs: list[np.ndarray] = []
    for series_id, (_, series) in enumerate(ordered.groupby(list(series_keys), sort=False)):
        n_windows = len(series) - window
        if n_windows < 1:
            continue  # too short to give a single (window -> next step) sample
        values = series[list(features)].to_numpy(dtype=np.float32)
        index = np.arange(window)[None, :] + np.arange(n_windows)[:, None]  # (M, window)
        xs.append(values[index])
        ys.append(series[target].to_numpy(dtype=np.float32)[window:])
        gs.append(np.full(n_windows, series_id, dtype=np.int64))
    if not xs:
        raise DataValidationError(
            f"No series is longer than the window ({window}); cannot build any sample"
        )
    return Windows(np.concatenate(xs), np.concatenate(ys), np.concatenate(gs))

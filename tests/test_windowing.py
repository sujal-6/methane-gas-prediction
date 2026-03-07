from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from methane_prediction.constants import NUMERIC_FEATURES, SERIES_KEYS, TARGET
from methane_prediction.data.windowing import make_windows
from methane_prediction.exceptions import DataValidationError
from tests.conftest import N_CROPS, N_DAYS, N_RUNS

FEATURES = (*NUMERIC_FEATURES, "Day")


def test_window_count_is_series_times_steps(synthetic_df: pd.DataFrame) -> None:
    w = make_windows(synthetic_df, window=5, features=FEATURES, target=TARGET)
    assert w.X.shape == (N_CROPS * N_RUNS * (N_DAYS - 5), 5, len(FEATURES))
    assert len(np.unique(w.groups)) == N_CROPS * N_RUNS  # Run_ID alone would give only N_RUNS


def test_windows_are_consecutive_days_inside_one_series(synthetic_df: pd.DataFrame) -> None:
    w = make_windows(synthetic_df, window=5, features=FEATURES, target=TARGET)
    days = w.X[:, :, FEATURES.index("Day")]
    assert np.all(np.diff(days, axis=1) == 1)  # never jumps across series or crops


def test_target_is_the_day_after_the_window(synthetic_df: pd.DataFrame) -> None:
    w = make_windows(synthetic_df, window=5, features=(*FEATURES, TARGET), target=TARGET)
    first = w.groups == 0
    history = w.X[first][:, :, -1]
    # the next window's last observed value is this window's target
    assert np.allclose(history[1:, -1], w.y[first][:-1])


def test_output_is_independent_of_row_order(synthetic_df: pd.DataFrame) -> None:
    a = make_windows(synthetic_df, window=5, features=FEATURES, target=TARGET)
    shuffled = synthetic_df.sample(frac=1.0, random_state=3)
    b = make_windows(shuffled, window=5, features=FEATURES, target=TARGET)
    assert np.array_equal(a.X, b.X)
    assert np.array_equal(a.y, b.y)


def test_series_keys_are_both_required() -> None:
    assert SERIES_KEYS == ("Crop", "Run_ID")


def test_missing_column_raises(synthetic_df: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="Missing columns"):
        make_windows(synthetic_df.drop(columns=["pH"]), window=5, features=FEATURES, target=TARGET)


def test_window_longer_than_every_series_raises(synthetic_df: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="longer than the window"):
        make_windows(synthetic_df, window=N_DAYS, features=FEATURES, target=TARGET)


def test_invalid_window_raises(synthetic_df: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError):
        make_windows(synthetic_df, window=0, features=FEATURES, target=TARGET)

"""Leakage-free splitting: whole series (or whole crops) go to exactly one partition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from methane_prediction.constants import CROP, SERIES_KEYS
from methane_prediction.exceptions import DataValidationError


@dataclass(frozen=True)
class SplitFrames:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def split_series(
    df: pd.DataFrame,
    *,
    test_size: float,
    val_size: float,
    seed: int,
    by: Literal["series", "crop"] = "series",
) -> SplitFrames:
    """Split BEFORE windowing so overlapping windows of one series never straddle partitions.

    ``by="series"`` holds out whole (Crop, Run_ID) experiments; ``by="crop"`` holds out whole
    crops, which measures generalisation to an unseen feedstock.
    """
    keys = list(SERIES_KEYS)
    series = df[keys].drop_duplicates().reset_index(drop=True)
    groups = series[CROP].to_numpy() if by == "crop" else np.arange(len(series))
    if len(np.unique(groups)) < 3:
        raise DataValidationError(f"Need at least 3 distinct {by} groups to make 3 partitions")

    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(outer.split(series, groups=groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=val_size / (1.0 - test_size), random_state=seed)
    train_rel, val_rel = next(inner.split(series.iloc[trainval_idx], groups=groups[trainval_idx]))
    train_idx, val_idx = trainval_idx[train_rel], trainval_idx[val_rel]

    def select(idx: np.ndarray) -> pd.DataFrame:
        part: pd.DataFrame = df.merge(series.iloc[idx], on=keys, how="inner")
        if part.empty:
            raise DataValidationError("A split partition came out empty; adjust the split sizes")
        return part

    return SplitFrames(select(train_idx), select(val_idx), select(test_idx))

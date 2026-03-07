from __future__ import annotations

import pandas as pd
import pytest

from methane_prediction.constants import SERIES_KEYS
from methane_prediction.data.splits import SplitFrames, split_series
from methane_prediction.exceptions import DataValidationError


def _series(frame: pd.DataFrame) -> set[tuple[str, int]]:
    return {(str(c), int(r)) for c, r in frame[list(SERIES_KEYS)].drop_duplicates().to_numpy()}


def _split(df: pd.DataFrame, by: str = "series", seed: int = 1) -> SplitFrames:
    return split_series(df, test_size=0.2, val_size=0.2, seed=seed, by=by)  # type: ignore[arg-type]


def test_series_partitions_are_disjoint_and_complete(synthetic_df: pd.DataFrame) -> None:
    s = _split(synthetic_df)
    train, val, test = _series(s.train), _series(s.val), _series(s.test)
    assert not (train & val) and not (train & test) and not (val & test)
    assert train | val | test == _series(synthetic_df)
    assert len(s.train) + len(s.val) + len(s.test) == len(synthetic_df)


def test_crop_split_never_shares_a_crop(synthetic_df: pd.DataFrame) -> None:
    s = _split(synthetic_df, by="crop")
    crops = [set(f["Crop"]) for f in (s.train, s.val, s.test)]
    assert not (crops[0] & crops[1]) and not (crops[0] & crops[2]) and not (crops[1] & crops[2])


def test_split_is_deterministic(synthetic_df: pd.DataFrame) -> None:
    assert _series(_split(synthetic_df, seed=5).test) == _series(_split(synthetic_df, seed=5).test)


def test_different_seed_gives_different_split(synthetic_df: pd.DataFrame) -> None:
    assert _series(_split(synthetic_df, seed=1).test) != _series(_split(synthetic_df, seed=2).test)


def test_too_few_groups_raises(synthetic_df: pd.DataFrame) -> None:
    two_crops = synthetic_df[synthetic_df["Crop"].isin(["crop_0", "crop_1"])]
    with pytest.raises(DataValidationError, match="at least 3"):
        _split(two_crops, by="crop")

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from methane_prediction.constants import METHANE_SCALED, MODEL_FEATURES, TARGET
from methane_prediction.data.preprocessing import DataPreprocessor
from methane_prediction.exceptions import DataValidationError, NotFittedError


def test_statistics_come_from_the_fit_data_only(synthetic_df: pd.DataFrame) -> None:
    train, other = (
        synthetic_df[synthetic_df["Crop"] < "crop_3"],
        synthetic_df[synthetic_df["Crop"] >= "crop_3"],
    )
    pre = DataPreprocessor().fit(train)
    assert pre.transform(train)[list(MODEL_FEATURES)].mean().abs().max() < 1e-9
    assert pre.transform(other)[list(MODEL_FEATURES)].mean().abs().max() > 0.1  # not re-fitted


def test_transform_before_fit_raises(synthetic_df: pd.DataFrame) -> None:
    with pytest.raises(NotFittedError):
        DataPreprocessor().transform(synthetic_df)


def test_missing_columns_raise(synthetic_df: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="Missing required columns"):
        DataPreprocessor().fit(synthetic_df.drop(columns=["VFA_mgL"]))


def test_missing_values_use_training_medians(synthetic_df: pd.DataFrame) -> None:
    pre = DataPreprocessor().fit(synthetic_df)
    one = synthetic_df.head(1).copy()  # a request with a single, incomplete row
    one["pH"] = np.nan
    out = pre.transform(one)
    expected = (pre.stats_["pH"]["median"] - pre.stats_["pH"]["mean"]) / pre.stats_["pH"]["std"]
    assert out["pH"].iloc[0] == pytest.approx(expected)
    assert not out[list(MODEL_FEATURES)].isna().any().any()


def test_json_round_trip_gives_identical_output(synthetic_df: pd.DataFrame) -> None:
    pre = DataPreprocessor().fit(synthetic_df)
    clone = DataPreprocessor.from_dict(json.loads(json.dumps(pre.to_dict())))
    cols = list(MODEL_FEATURES)
    assert np.allclose(pre.transform(synthetic_df)[cols], clone.transform(synthetic_df)[cols])


def test_inverse_target_recovers_cubic_metres(synthetic_df: pd.DataFrame) -> None:
    pre = DataPreprocessor().fit(synthetic_df)
    out = pre.transform(synthetic_df)
    assert np.allclose(pre.inverse_target(out[METHANE_SCALED].to_numpy()), out[TARGET].to_numpy())


def test_predictions_are_never_negative(synthetic_df: pd.DataFrame) -> None:
    pre = DataPreprocessor().fit(synthetic_df)
    assert (pre.inverse_prediction(np.array([-50.0, 0.0, 1.0])) >= 0).all()


def test_unseen_crop_needs_no_special_handling(synthetic_df: pd.DataFrame) -> None:
    pre = DataPreprocessor().fit(synthetic_df)
    new = synthetic_df.head(20).assign(Crop="never seen before")
    assert len(pre.transform(new)) == 20


def test_bad_state_is_rejected() -> None:
    with pytest.raises(DataValidationError):
        DataPreprocessor.from_dict({"version": 99, "stats": {}})


def test_rows_with_null_series_keys_are_kept(synthetic_df: pd.DataFrame) -> None:
    """Null Crop/Run_ID (e.g. an API request that omits them) must not drop rows."""
    pre = DataPreprocessor().fit(synthetic_df)
    anonymous = synthetic_df.head(10).assign(Crop=None, Run_ID=None)
    assert len(pre.transform(anonymous)) == 10

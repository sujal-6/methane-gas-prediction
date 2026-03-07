from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from methane_prediction.config import Settings
from methane_prediction.constants import METHANE_SCALED, REQUIRED_INFERENCE_COLUMNS
from methane_prediction.data.windowing import make_windows
from methane_prediction.exceptions import (
    ArtifactNotFoundError,
    ConfigError,
    DataValidationError,
    InsufficientHistoryError,
    InvalidArtifactError,
)
from methane_prediction.inference.bundle import load_all_bundles, load_bundle
from methane_prediction.training.pipeline import (
    PERSISTENCE,
    load_dataset,
    read_split_info,
    run_training,
    series_frame,
)
from methane_prediction.training.pipeline import test_frame as held_out_frame
from tests.conftest import WINDOW, make_settings

COLS = list(REQUIRED_INFERENCE_COLUMNS)


def _history(df: pd.DataFrame, n: int) -> pd.DataFrame:
    return df[(df["Crop"] == "crop_1") & (df["Run_ID"] == 2)].sort_values("Day").iloc[:n][COLS]


# ----------------------------------------------------------------------- training run
def test_training_writes_bundles_and_reports(trained: Settings) -> None:
    for name in ("tcn", "lstm", "rnn"):
        for file in ("manifest.json", "weights.pt", "preprocessor.json"):
            assert (trained.output.artifact_dir / name / file).is_file()
    report = json.loads((trained.output.report_dir / "model_comparison.json").read_text())
    assert set(report) == {PERSISTENCE, "TCN", "LSTM", "RNN"}
    assert all(np.isfinite(v) for m in report.values() for v in m.values())


def test_recorded_split_has_no_overlap(trained: Settings) -> None:
    info = read_split_info(trained.output.report_dir)
    assert info is not None
    parts = [{tuple(k) for k in info[p]} for p in ("train", "val", "test")]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])


def test_held_out_frame_follows_the_recorded_split(
    trained: Settings, synthetic_df: pd.DataFrame
) -> None:
    info = read_split_info(trained.output.report_dir)
    assert info is not None
    held = held_out_frame(trained, synthetic_df)
    assert {tuple(k) for k in held[["Crop", "Run_ID"]].drop_duplicates().to_numpy().tolist()} == {
        tuple(k) for k in info["test"]
    }


def test_series_frame_selects_only_requested_series(synthetic_df: pd.DataFrame) -> None:
    sub = series_frame(synthetic_df, [["crop_0", 1]])
    assert set(sub["Crop"]) == {"crop_0"} and set(sub["Run_ID"]) == {1}


def test_unknown_model_name_is_a_config_error(tmp_path: Path, csv_path: Path) -> None:
    with pytest.raises(ConfigError, match="gru"):
        run_training(make_settings(tmp_path, csv_path), model_names=["gru"])


def test_max_series_limits_the_data_used(tmp_path: Path, csv_path: Path) -> None:
    run_training(make_settings(tmp_path, csv_path), model_names=["lstm"], max_series=12)
    info = read_split_info(tmp_path / "reports")
    assert info is not None
    assert sum(len(info[p]) for p in ("train", "val", "test")) == 12


def test_crop_holdout_mode_trains(tmp_path: Path, csv_path: Path) -> None:
    run_training(make_settings(tmp_path, csv_path, split_by="crop"), model_names=["rnn"])
    info = read_split_info(tmp_path / "reports")
    assert info is not None
    assert not ({k[0] for k in info["train"]} & {k[0] for k in info["test"]})


def test_load_dataset_validation(tmp_path: Path, synthetic_df: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="not found"):
        load_dataset(tmp_path / "missing.csv")
    broken = tmp_path / "broken.csv"
    synthetic_df.drop(columns=["pH"]).to_csv(broken, index=False)
    with pytest.raises(DataValidationError, match="missing columns"):
        load_dataset(broken)


# ------------------------------------------------------------------------------ bundle
def test_bundle_round_trip_predicts_identically(
    trained: Settings, synthetic_df: pd.DataFrame
) -> None:
    a = load_bundle(trained.output.artifact_dir / "tcn")
    b = load_bundle(trained.output.artifact_dir / "tcn")
    held = held_out_frame(trained, synthetic_df)
    w = make_windows(
        a.preprocessor.transform(held),
        window=a.window,
        features=a.manifest.features,
        target=METHANE_SCALED,
    )
    assert np.array_equal(a.predict_windows(w.X), b.predict_windows(w.X))
    assert a.manifest.model_params == {"channels": [8, 8], "kernel_size": 3, "dropout": 0.0}


def test_forecast_is_a_finite_non_negative_number(
    trained: Settings, synthetic_df: pd.DataFrame
) -> None:
    bundle = load_bundle(trained.output.artifact_dir / "lstm")
    value = bundle.forecast_next_day(_history(synthetic_df, WINDOW + 3))
    assert np.isfinite(value) and value >= 0.0


def test_forecast_uses_only_the_last_window_of_a_longer_history(
    trained: Settings, synthetic_df: pd.DataFrame
) -> None:
    bundle = load_bundle(trained.output.artifact_dir / "lstm")
    long = _history(synthetic_df, 20)
    assert bundle.forecast_next_day(long) == pytest.approx(
        bundle.forecast_next_day(long.tail(WINDOW))
    )


def test_forecast_input_validation(trained: Settings, synthetic_df: pd.DataFrame) -> None:
    bundle = load_bundle(trained.output.artifact_dir / "lstm")
    good = _history(synthetic_df, WINDOW + 2)
    with pytest.raises(InsufficientHistoryError):
        bundle.forecast_next_day(good.head(WINDOW - 1))
    with pytest.raises(DataValidationError, match="Missing required columns"):
        bundle.forecast_next_day(good.drop(columns=["pH"]))
    with pytest.raises(DataValidationError, match="unique"):
        bundle.forecast_next_day(pd.concat([good, good.tail(1)]))
    gap = good.copy()
    gap.loc[gap.index[-2], "Day"] = 100
    with pytest.raises(DataValidationError, match="consecutive"):
        bundle.forecast_next_day(gap)


def test_missing_and_corrupt_bundles(trained: Settings, tmp_path: Path) -> None:
    with pytest.raises(ArtifactNotFoundError, match="methane train"):
        load_bundle(tmp_path / "nothing")
    with pytest.raises(ArtifactNotFoundError):
        load_all_bundles(tmp_path)

    broken = tmp_path / "broken"
    broken.mkdir()
    for f in ("manifest.json", "weights.pt", "preprocessor.json"):
        (broken / f).write_text("not valid")
    with pytest.raises(InvalidArtifactError):
        load_bundle(broken)


def test_weights_from_a_different_architecture_are_rejected(
    trained: Settings, tmp_path: Path
) -> None:
    import shutil

    copy = tmp_path / "mismatch"
    shutil.copytree(trained.output.artifact_dir / "lstm", copy)
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["model_params"] = {"hidden_size": 99}  # no longer matches weights.pt
    (copy / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(InvalidArtifactError):
        load_bundle(copy)


def test_load_all_bundles_finds_every_model(trained: Settings) -> None:
    assert sorted(load_all_bundles(trained.output.artifact_dir)) == ["lstm", "rnn", "tcn"]

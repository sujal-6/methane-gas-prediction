"""End-to-end training: load, split, fit, window, train, evaluate, save."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from methane_prediction.config import Settings
from methane_prediction.constants import (
    METHANE_FEATURE_INDEX,
    METHANE_SCALED,
    MODEL_FEATURES,
    REQUIRED_TRAINING_COLUMNS,
    SERIES_KEYS,
)
from methane_prediction.data.preprocessing import DataPreprocessor
from methane_prediction.data.splits import SplitFrames, split_series
from methane_prediction.data.windowing import Windows, make_windows
from methane_prediction.evaluation.metrics import evaluate
from methane_prediction.exceptions import ConfigError, DataValidationError
from methane_prediction.inference.bundle import save_bundle
from methane_prediction.inference.predictor import MethanePredictor
from methane_prediction.models.registry import available_models, build_model
from methane_prediction.reproducibility import set_seed
from methane_prediction.training.trainer import train_model

logger = logging.getLogger(__name__)

PERSISTENCE = "PERSISTENCE"


def load_dataset(
    path: str | Path, *, max_series: int | None = None, seed: int = 42
) -> pd.DataFrame:
    """Read the raw CSV, validate its schema and optionally keep a random subset of series."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise DataValidationError(f"Dataset not found: {csv_path}")
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_TRAINING_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Dataset is missing columns: {missing}")
    if df[list(SERIES_KEYS)].isna().any().any():
        raise DataValidationError("Series key columns (Crop, Run_ID) must not contain NaN")
    if max_series is not None:
        series = df[list(SERIES_KEYS)].drop_duplicates().sample(frac=1.0, random_state=seed)
        df = df.merge(series.head(max_series), on=list(SERIES_KEYS), how="inner")
    return df


def split_dataset(settings: Settings, df: pd.DataFrame) -> SplitFrames:
    """Deterministic train/val/test split derived only from the config and the data."""
    return split_series(
        df,
        test_size=settings.data.test_split,
        val_size=settings.data.val_split,
        seed=settings.training.seed,
        by=settings.data.split_by,
    )


def to_windows(preprocessor: DataPreprocessor, frame: pd.DataFrame, window: int) -> Windows:
    return make_windows(
        preprocessor.transform(frame),
        window=window,
        features=MODEL_FEATURES,
        target=METHANE_SCALED,
    )


def evaluate_windows(
    preprocessor: DataPreprocessor, windows: Windows, predictor: MethanePredictor
) -> dict[str, float]:
    """Metrics in cubic metres on the supplied windows."""
    y_true = preprocessor.inverse_target(windows.y)
    y_pred = preprocessor.inverse_prediction(predictor.predict_batch(windows.X))
    return evaluate(y_true, y_pred)


def persistence_report(preprocessor: DataPreprocessor, windows: Windows) -> dict[str, float]:
    """Naive baseline: tomorrow's methane equals today's. A model must beat this."""
    y_true = preprocessor.inverse_target(windows.y)
    y_pred = preprocessor.inverse_target(windows.X[:, -1, METHANE_FEATURE_INDEX])
    return evaluate(y_true, y_pred)


def run_training(
    settings: Settings,
    *,
    model_names: Sequence[str] | None = None,
    max_series: int | None = None,
) -> dict[str, dict[str, float]]:
    """Train the requested models and return ``{MODEL: metrics}`` computed on held-out test data."""
    names = list(model_names) if model_names else available_models()
    unknown = [n for n in names if n not in available_models()]
    if unknown:
        raise ConfigError(f"Unknown model(s) {unknown}; available: {available_models()}")

    seed = settings.training.seed
    set_seed(seed)
    df = load_dataset(settings.data.raw_path, max_series=max_series, seed=seed)
    splits = split_dataset(settings, df)

    preprocessor = DataPreprocessor().fit(splits.train)  # training partition only
    window = settings.data.window_size
    train_w = to_windows(preprocessor, splits.train, window)
    val_w = to_windows(preprocessor, splits.val, window)
    test_w = to_windows(preprocessor, splits.test, window)
    logger.info(
        "windows: train=%d val=%d test=%d (split_by=%s)",
        len(train_w.y),
        len(val_w.y),
        len(test_w.y),
        settings.data.split_by,
    )

    comparison: dict[str, dict[str, float]] = {
        PERSISTENCE: persistence_report(preprocessor, test_w)
    }
    for name in names:
        logger.info("training %s", name.upper())
        set_seed(seed)  # every model starts from the same seed, independent of run order
        params = settings.model_params(name)
        model = build_model(name, num_features=len(MODEL_FEATURES), params=params)
        history = train_model(
            model,
            train_w.X,
            train_w.y,
            val_w.X,
            val_w.y,
            epochs=settings.training.epochs,
            lr=settings.training.learning_rate,
            batch_size=settings.training.batch_size,
            patience=settings.training.patience,
            seed=seed,
        )
        predictor = MethanePredictor(model, device="cpu")
        metrics = evaluate_windows(preprocessor, test_w, predictor)
        comparison[name.upper()] = {
            **metrics,
            "best_epoch": float(history.best_epoch),
            "epochs_run": float(history.epochs_run),
        }
        save_bundle(
            settings.output.artifact_dir / name,
            model=model,
            model_name=name,
            model_params=params,
            preprocessor=preprocessor,
            window=window,
            metrics=metrics,
        )

    _write_reports(settings, comparison, splits)
    return comparison


def _series_keys(frame: pd.DataFrame) -> list[list[str | int]]:
    keys = frame[list(SERIES_KEYS)].drop_duplicates().to_numpy()
    return [[str(crop), int(run)] for crop, run in keys]


def read_split_info(report_dir: str | Path) -> dict[str, Any] | None:
    """The exact partition used at training time, or None if no training run is on disk."""
    path = Path(report_dir) / "split.json"
    if not path.is_file():
        return None
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def series_frame(df: pd.DataFrame, keys: Sequence[Sequence[str | int]]) -> pd.DataFrame:
    """Rows of ``df`` that belong to the listed (Crop, Run_ID) series."""
    wanted = pd.DataFrame(list(keys), columns=list(SERIES_KEYS))
    merged: pd.DataFrame = df.merge(wanted, on=list(SERIES_KEYS), how="inner")
    return merged


def test_frame(settings: Settings, df: pd.DataFrame) -> pd.DataFrame:
    """Held-out rows. Uses the recorded training split when present, else re-derives it."""
    info = read_split_info(settings.output.report_dir)
    if info is not None:
        return series_frame(df, info["test"])
    return split_dataset(settings, df).test


def _write_reports(
    settings: Settings, comparison: dict[str, dict[str, float]], splits: SplitFrames
) -> None:
    report_dir = settings.output.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "model_comparison.json").write_text(
        json.dumps(comparison, indent=4), encoding="utf-8"
    )
    split_info = {
        "split_by": settings.data.split_by,
        "train": _series_keys(splits.train),
        "val": _series_keys(splits.val),
        "test": _series_keys(splits.test),
    }
    (report_dir / "split.json").write_text(json.dumps(split_info), encoding="utf-8")
    logger.info("reports written to %s", report_dir)


__all__ = [
    "PERSISTENCE",
    "evaluate_windows",
    "load_dataset",
    "persistence_report",
    "read_split_info",
    "run_training",
    "series_frame",
    "split_dataset",
    "test_frame",
    "to_windows",
]

"""Self-describing model bundle: weights + manifest + preprocessor statistics.

Layout of one bundle directory::

    manifest.json        architecture name + hyper-parameters, features, window, test metrics
    weights.pt           state_dict (loaded with weights_only=True)
    preprocessor.json    training-set statistics (plain JSON, no pickle)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ValidationError

from methane_prediction.constants import DAY, MODEL_FEATURES, REQUIRED_INFERENCE_COLUMNS
from methane_prediction.data.preprocessing import DataPreprocessor
from methane_prediction.exceptions import (
    ArtifactNotFoundError,
    DataValidationError,
    InsufficientHistoryError,
    InvalidArtifactError,
)
from methane_prediction.inference.predictor import MethanePredictor
from methane_prediction.models.registry import build_model

_MANIFEST = "manifest.json"
_WEIGHTS = "weights.pt"
_PREPROCESSOR = "preprocessor.json"
_SCHEMA_VERSION = 1


def _package_version() -> str:
    try:
        return version("methane-prediction")
    except PackageNotFoundError:
        return "0+unknown"


class Manifest(BaseModel):
    schema_version: int = _SCHEMA_VERSION
    model_name: str
    model_params: dict[str, Any]
    features: list[str]
    window: int
    metrics: dict[str, float]
    package_version: str
    torch_version: str
    created_at: datetime


@dataclass
class ModelBundle:
    manifest: Manifest
    predictor: MethanePredictor
    preprocessor: DataPreprocessor

    @property
    def window(self) -> int:
        return self.manifest.window

    def predict_windows(self, windows: np.ndarray) -> np.ndarray:
        """Preprocessed windows (N, T, F) -> methane in m³, shape (N,)."""
        return self.preprocessor.inverse_prediction(self.predictor.predict_batch(windows))

    def forecast_next_day(self, history: pd.DataFrame) -> float:
        """Predict methane (m³) for the day after the last row of a raw, unscaled history."""
        missing = [c for c in REQUIRED_INFERENCE_COLUMNS if c not in history.columns]
        if missing:
            raise DataValidationError(f"Missing required columns: {missing}")
        if len(history) < self.window:
            raise InsufficientHistoryError(
                f"At least {self.window} daily rows are required, got {len(history)}"
            )
        if history[DAY].duplicated().any():
            raise DataValidationError("Day values must be unique within one series")

        processed = self.preprocessor.transform(history)
        recent = processed.tail(self.window)
        if not np.all(np.diff(recent[DAY].to_numpy()) == 1):
            raise DataValidationError(
                f"The last {self.window} rows must be consecutive days (Day increasing by 1)"
            )
        windows = recent[list(self.manifest.features)].to_numpy(dtype=np.float32)[None, ...]
        return float(self.predict_windows(windows)[0])


def save_bundle(
    directory: str | Path,
    *,
    model: torch.nn.Module,
    model_name: str,
    model_params: dict[str, Any],
    preprocessor: DataPreprocessor,
    window: int,
    metrics: dict[str, float],
) -> Path:
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(
        model_name=model_name,
        model_params=model_params,
        features=list(MODEL_FEATURES),
        window=window,
        metrics=metrics,
        package_version=_package_version(),
        torch_version=str(torch.__version__),
        created_at=datetime.now(timezone.utc),
    )
    torch.save(model.state_dict(), out / _WEIGHTS)
    (out / _PREPROCESSOR).write_text(json.dumps(preprocessor.to_dict(), indent=2), encoding="utf-8")
    (out / _MANIFEST).write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return out


def load_bundle(directory: str | Path) -> ModelBundle:
    path = Path(directory)
    for name in (_MANIFEST, _WEIGHTS, _PREPROCESSOR):
        if not (path / name).is_file():
            raise ArtifactNotFoundError(f"{path / name} not found. Run `methane train` first.")
    try:
        manifest = Manifest.model_validate_json((path / _MANIFEST).read_text(encoding="utf-8"))
        if manifest.schema_version != _SCHEMA_VERSION:
            raise InvalidArtifactError(
                f"{path}: unsupported bundle schema {manifest.schema_version}"
            )
        preprocessor = DataPreprocessor.from_dict(
            json.loads((path / _PREPROCESSOR).read_text(encoding="utf-8"))
        )
        network = build_model(
            manifest.model_name,
            num_features=len(manifest.features),
            params=manifest.model_params,
        )
        state = torch.load(path / _WEIGHTS, map_location="cpu", weights_only=True)
        network.load_state_dict(state)
    except (ValidationError, json.JSONDecodeError, RuntimeError, DataValidationError) as exc:
        raise InvalidArtifactError(f"{path} is not a valid model bundle: {exc}") from exc
    return ModelBundle(manifest, MethanePredictor(network, device="cpu"), preprocessor)


def load_all_bundles(root: str | Path) -> dict[str, ModelBundle]:
    """Load every bundle directly under ``root``; raises if none exist."""
    base = Path(root)
    bundles = {
        child.name: load_bundle(child)
        for child in sorted(base.iterdir() if base.is_dir() else [])
        if (child / _MANIFEST).is_file()
    }
    if not bundles:
        raise ArtifactNotFoundError(f"No model bundles found in {base}. Run `methane train` first.")
    return bundles

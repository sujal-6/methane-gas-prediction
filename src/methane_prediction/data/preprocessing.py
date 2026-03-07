"""Fit-on-train preprocessing, serialisable to plain JSON (no pickle)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from methane_prediction.constants import (
    DAY,
    DAY_SCALED,
    METHANE_SCALED,
    NUMERIC_FEATURES,
    SERIES_KEYS,
    TARGET,
)
from methane_prediction.exceptions import DataValidationError, NotFittedError

_STATE_VERSION = 1
_SCALED_COLUMNS = (*NUMERIC_FEATURES, DAY, TARGET)


class DataPreprocessor:
    """Imputes missing values and standardises features and target.

    All statistics (mean, std, median) come from the data passed to :meth:`fit`, i.e. the
    training partition only. At inference nothing is recomputed from the request.
    The label-encoded crop of the original code is intentionally gone: the three static
    covariates identify a crop uniquely, and unseen crops therefore need no special handling.
    """

    def __init__(self) -> None:
        self.stats_: dict[str, dict[str, float]] = {}

    @property
    def is_fitted(self) -> bool:
        return bool(self.stats_)

    # ------------------------------------------------------------------ fitting
    def fit(self, df: pd.DataFrame) -> DataPreprocessor:
        self._require_columns(df, _SCALED_COLUMNS)
        stats: dict[str, dict[str, float]] = {}
        for col in _SCALED_COLUMNS:
            values = pd.to_numeric(df[col], errors="coerce").dropna()
            if values.empty:
                raise DataValidationError(f"Column {col!r} has no numeric values to fit on")
            std = float(values.std(ddof=0))
            stats[col] = {
                "mean": float(values.mean()),
                "std": std if std > 0.0 else 1.0,
                "median": float(values.median()),
            }
        self.stats_ = stats
        return self

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    # ------------------------------------------------------------ transformation
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a scaled copy sorted by (series keys, Day) with the model feature columns."""
        if not self.is_fitted:
            raise NotFittedError("DataPreprocessor must be fitted before transform()")
        self._require_columns(df, _SCALED_COLUMNS)

        keys = [k for k in SERIES_KEYS if k in df.columns]
        out: pd.DataFrame = df.sort_values([*keys, DAY], kind="stable").reset_index(drop=True)
        for col in _SCALED_COLUMNS:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        out[list(_SCALED_COLUMNS)] = out[list(_SCALED_COLUMNS)].replace([np.inf, -np.inf], np.nan)

        # Forward-fill inside each series, then fall back to the TRAINING medians.
        if keys:
            out[list(_SCALED_COLUMNS)] = out.groupby(keys, sort=False, dropna=False)[
                list(_SCALED_COLUMNS)
            ].ffill()
        else:
            out[list(_SCALED_COLUMNS)] = out[list(_SCALED_COLUMNS)].ffill()
        for col in _SCALED_COLUMNS:
            out[col] = out[col].fillna(self.stats_[col]["median"])

        for col in NUMERIC_FEATURES:
            out[col] = self._scale(out[col], col)
        out[DAY_SCALED] = self._scale(out[DAY], DAY)
        out[METHANE_SCALED] = self._scale(out[TARGET], TARGET)
        return out

    def inverse_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """Convert scaled methane back to cubic metres."""
        if not self.is_fitted:
            raise NotFittedError("DataPreprocessor must be fitted before inverse_target()")
        s = self.stats_[TARGET]
        result: np.ndarray = np.asarray(y_scaled, dtype=np.float64) * s["std"] + s["mean"]
        return result

    def inverse_prediction(self, y_scaled: np.ndarray) -> np.ndarray:
        """Like :meth:`inverse_target`, but clipped at 0: methane yield cannot be negative."""
        clipped: np.ndarray = np.maximum(self.inverse_target(y_scaled), 0.0)
        return clipped

    # ------------------------------------------------------------ serialisation
    def to_dict(self) -> dict[str, Any]:
        return {"version": _STATE_VERSION, "stats": self.stats_}

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> DataPreprocessor:
        if state.get("version") != _STATE_VERSION or not isinstance(state.get("stats"), dict):
            raise DataValidationError("Unsupported preprocessor state")
        stats = state["stats"]
        missing = [c for c in _SCALED_COLUMNS if c not in stats]
        if missing:
            raise DataValidationError(f"Preprocessor state lacks statistics for {missing}")
        obj = cls()
        obj.stats_ = {c: {k: float(v) for k, v in stats[c].items()} for c in stats}
        return obj

    # ----------------------------------------------------------------- helpers
    def _scale(self, values: pd.Series, col: str) -> pd.Series:
        s = self.stats_[col]
        return (values - s["mean"]) / s["std"]

    @staticmethod
    def _require_columns(df: pd.DataFrame, columns: tuple[str, ...]) -> None:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise DataValidationError(f"Missing required columns: {missing}")

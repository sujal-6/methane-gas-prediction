from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from methane_prediction.config import (
    DataConfig,
    ModelsConfig,
    OutputConfig,
    RecurrentParams,
    Settings,
    TCNParams,
    TrainingConfig,
)
from methane_prediction.training.pipeline import run_training

N_CROPS, N_RUNS, N_DAYS, WINDOW = 6, 5, 30, 5


def make_synthetic_frame(seed: int = 0) -> pd.DataFrame:
    """Small stand-in for the real CSV: same columns, same (Crop, Run_ID) structure."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(N_CROPS):
        vs, cn, lignin = 80.0 + 2 * c, 20.0 + c, 10.0 + 1.5 * c  # constant per crop
        amplitude = 0.01 + 0.004 * c
        for run in range(N_RUNS):  # Run_ID is reused by every crop, as in the real data
            for day in range(1, N_DAYS + 1):
                curve = amplitude * (day / 8) * np.exp(1 - day / 8)
                rows.append(
                    {
                        "Crop": f"crop_{c}",
                        "Run_ID": run,
                        "Day": day,
                        "Temperature_C": 37 + rng.normal(0, 0.5),
                        "pH": 7 + rng.normal(0, 0.1),
                        "VFA_mgL": 500 + rng.normal(0, 20),
                        "VS_percent": vs,
                        "CN_Ratio": cn,
                        "Lignin_percent": lignin,
                        "Daily_Methane_m3": max(curve + rng.normal(0, 0.0003), 0.0),
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    return make_synthetic_frame()


def make_settings(root: Path, csv_path: Path, *, split_by: str = "series") -> Settings:
    return Settings(
        data=DataConfig(
            raw_path=csv_path,
            window_size=WINDOW,
            test_split=0.2,
            val_split=0.2,
            split_by=split_by,  # type: ignore[arg-type]
        ),
        training=TrainingConfig(batch_size=64, epochs=3, learning_rate=0.005, patience=3, seed=7),
        models=ModelsConfig(
            tcn=TCNParams(channels=[8, 8], kernel_size=3),
            lstm=RecurrentParams(hidden_size=8),
            rnn=RecurrentParams(hidden_size=8),
        ),
        output=OutputConfig(artifact_dir=root / "artifacts", report_dir=root / "reports"),
    )


@pytest.fixture(scope="session")
def csv_path(tmp_path_factory: pytest.TempPathFactory, synthetic_df: pd.DataFrame) -> Path:
    path = tmp_path_factory.mktemp("data") / "synthetic.csv"
    synthetic_df.to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def trained(tmp_path_factory: pytest.TempPathFactory, csv_path: Path) -> Settings:
    """Settings whose artifacts/ and reports/ were produced by a real (tiny) training run."""
    settings = make_settings(tmp_path_factory.mktemp("run"), csv_path)
    run_training(settings)
    return settings

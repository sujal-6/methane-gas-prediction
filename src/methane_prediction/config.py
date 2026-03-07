"""Typed, validated configuration. Unknown keys are rejected so typos fail loudly."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from methane_prediction.exceptions import ConfigError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectConfig(_Strict):
    name: str = "methane-gas-prediction"
    version: str = "0.2.0"


class DataConfig(_Strict):
    raw_path: Path = Path("data/raw/methane_gas_from_different_crops.csv")
    window_size: int = Field(default=14, ge=1)
    test_split: float = Field(default=0.2, gt=0.0, lt=1.0)
    val_split: float = Field(default=0.1, gt=0.0, lt=1.0)
    # "series": hold out whole (Crop, Run_ID) experiments.
    # "crop":   hold out whole crops, i.e. measure generalisation to an unseen feedstock.
    split_by: Literal["series", "crop"] = "series"

    @model_validator(mode="after")
    def _splits_leave_training_data(self) -> DataConfig:
        if self.test_split + self.val_split >= 1.0:
            raise ValueError("test_split + val_split must be < 1.0")
        return self


class TrainingConfig(_Strict):
    batch_size: int = Field(default=128, ge=1)
    epochs: int = Field(default=30, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    patience: int = Field(default=5, ge=1)
    seed: int = 42


class TCNParams(_Strict):
    channels: list[int] = Field(default_factory=lambda: [64, 128, 256], min_length=1)
    kernel_size: int = Field(default=3, ge=1)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)


class RecurrentParams(_Strict):
    hidden_size: int = Field(default=64, ge=1)


class ModelsConfig(_Strict):
    tcn: TCNParams = Field(default_factory=TCNParams)
    lstm: RecurrentParams = Field(default_factory=RecurrentParams)
    rnn: RecurrentParams = Field(default_factory=RecurrentParams)


class OutputConfig(_Strict):
    artifact_dir: Path = Path("artifacts")
    report_dir: Path = Path("reports")


class Settings(_Strict):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    def model_params(self, name: str) -> dict[str, Any]:
        """Constructor keyword arguments for the model called ``name``."""
        params: BaseModel | None = getattr(self.models, name, None)
        if params is None:
            raise ConfigError(f"No hyper-parameters configured for model {name!r}")
        return params.model_dump()


def load_settings(path: str | Path) -> Settings:
    """Read and validate a YAML config file."""
    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found: {config_path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file is not valid YAML: {config_path}") from exc
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Config root must be a mapping, got {type(raw).__name__}")
    try:
        return Settings.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in {config_path}:\n{exc}") from exc

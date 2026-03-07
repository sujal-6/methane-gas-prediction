from __future__ import annotations

from pathlib import Path

import pytest

from methane_prediction.config import load_settings
from methane_prediction.exceptions import ConfigError

ROOT = Path(__file__).resolve().parents[1]


def test_default_config_is_valid() -> None:
    s = load_settings(ROOT / "configs" / "default.yaml")
    assert s.data.window_size == 14
    assert s.model_params("tcn")["channels"] == [64, 128, 256]
    assert s.model_params("lstm") == {"hidden_size": 64}


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("training:\n  epochz: 3\n")
    with pytest.raises(ConfigError, match="epochz"):
        load_settings(path)


def test_scalar_channels_are_rejected(tmp_path: Path) -> None:
    """The legacy config had `channels: 64`, which the old code silently ignored."""
    path = tmp_path / "c.yaml"
    path.write_text("models:\n  tcn:\n    channels: 64\n")
    with pytest.raises(ConfigError, match="channels"):
        load_settings(path)


def test_splits_must_leave_training_data(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("data:\n  test_split: 0.6\n  val_split: 0.5\n")
    with pytest.raises(ConfigError):
        load_settings(path)


def test_missing_file_and_bad_yaml(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [unclosed")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_settings(bad)
    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("- just\n- a list\n")
    with pytest.raises(ConfigError, match="mapping"):
        load_settings(scalar)


def test_empty_file_uses_defaults(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("")
    assert load_settings(path).training.seed == 42

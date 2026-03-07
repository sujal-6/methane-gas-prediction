from __future__ import annotations

from pathlib import Path

import yaml
from typer.testing import CliRunner

from methane_prediction.cli.main import app

runner = CliRunner()


def _config(tmp_path: Path, csv_path: Path) -> Path:
    cfg = {
        "data": {"raw_path": str(csv_path), "window_size": 5, "test_split": 0.2, "val_split": 0.2},
        "training": {
            "batch_size": 64,
            "epochs": 2,
            "learning_rate": 0.005,
            "patience": 2,
            "seed": 3,
        },
        "models": {
            "tcn": {"channels": [8, 8]},
            "lstm": {"hidden_size": 8},
            "rnn": {"hidden_size": 8},
        },
        "output": {
            "artifact_dir": str(tmp_path / "artifacts"),
            "report_dir": str(tmp_path / "reports"),
        },
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_train_then_evaluate(tmp_path: Path, csv_path: Path) -> None:
    cfg = _config(tmp_path, csv_path)
    result = runner.invoke(app, ["train", "-c", str(cfg), "-m", "lstm"])
    assert result.exit_code == 0, result.output
    assert "PERSISTENCE" in result.output and "LSTM" in result.output

    result = runner.invoke(app, ["evaluate", "-c", str(cfg), "-m", "lstm"])
    assert result.exit_code == 0, result.output
    assert "held-out windows" in result.output
    assert (tmp_path / "reports" / "lstm_predictions.png").is_file()
    assert (tmp_path / "reports" / "LSTM_report.json").is_file()


def test_evaluating_an_untrained_model_fails_cleanly(tmp_path: Path, csv_path: Path) -> None:
    result = runner.invoke(app, ["evaluate", "-c", str(_config(tmp_path, csv_path)), "-m", "tcn"])
    assert result.exit_code == 1
    assert "methane train" in result.output


def test_bad_config_fails_cleanly(tmp_path: Path) -> None:
    result = runner.invoke(app, ["train", "-c", str(tmp_path / "missing.yaml")])
    assert result.exit_code == 1 and "not found" in result.output


def test_version_flag() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0 and result.output.strip()

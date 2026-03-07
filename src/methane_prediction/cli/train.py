"""`methane train`: train models on the configured dataset and write bundles + reports."""

from __future__ import annotations

from pathlib import Path

import typer

from methane_prediction.config import load_settings
from methane_prediction.training.pipeline import run_training


def run_train(
    config: Path,
    models: list[str] | None = None,
    max_series: int | None = None,
) -> dict[str, dict[str, float]]:
    settings = load_settings(config)
    results = run_training(settings, model_names=models, max_series=max_series)

    typer.echo(f"\nHeld-out test results (split_by={settings.data.split_by}):")
    typer.echo(f"{'model':<12}{'RMSE':>12}{'MAE':>12}{'R2':>9}{'WAPE':>9}")
    for name, m in results.items():
        typer.echo(f"{name:<12}{m['RMSE']:>12.6f}{m['MAE']:>12.6f}{m['R2']:>9.4f}{m['WAPE']:>9.3f}")
    typer.echo(
        f"\nBundles: {settings.output.artifact_dir}/<model>   Reports: {settings.output.report_dir}"
    )
    return results

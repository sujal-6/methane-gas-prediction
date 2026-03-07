"""`methane evaluate`: score one saved bundle on the held-out series recorded at training time."""

from __future__ import annotations

from pathlib import Path

import typer

from methane_prediction.config import load_settings
from methane_prediction.constants import METHANE_SCALED
from methane_prediction.data.windowing import make_windows
from methane_prediction.evaluation.metrics import evaluate
from methane_prediction.evaluation.plots import plot_predictions
from methane_prediction.evaluation.report import generate_report
from methane_prediction.exceptions import DataValidationError
from methane_prediction.inference.bundle import load_bundle
from methane_prediction.training.pipeline import load_dataset, persistence_report, test_frame


def run_evaluate(config: Path, model_name: str = "tcn", plot: bool = True) -> dict[str, float]:
    settings = load_settings(config)
    bundle = load_bundle(settings.output.artifact_dir / model_name)

    dataset = load_dataset(settings.data.raw_path)
    held_out = test_frame(settings, dataset)
    if held_out.empty:
        raise DataValidationError("No held-out series found; run `methane train` first")

    windows = make_windows(
        bundle.preprocessor.transform(held_out),
        window=bundle.window,
        features=bundle.manifest.features,
        target=METHANE_SCALED,
    )
    y_true = bundle.preprocessor.inverse_target(windows.y)
    y_pred = bundle.predict_windows(windows.X)
    metrics = evaluate(y_true, y_pred)
    baseline = persistence_report(bundle.preprocessor, windows)

    typer.echo(f"\n{model_name.upper()} on {len(y_true)} held-out windows:")
    for key, value in metrics.items():
        typer.echo(f"  {key}: {value:.6f}")
    typer.echo(f"  (persistence baseline R2: {baseline['R2']:.4f})")

    report = generate_report(
        metrics, model_name=model_name.upper(), output_dir=settings.output.report_dir
    )
    typer.echo(f"Report: {report}")
    if plot:
        image = settings.output.report_dir / f"{model_name}_predictions.png"
        plot_predictions(
            y_true[:200], y_pred[:200], title=f"{model_name.upper()} (held-out)", save_path=image
        )
        typer.echo(f"Plot:   {image}")
    return metrics

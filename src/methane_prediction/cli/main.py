"""Command-line entry point: ``methane train | evaluate | serve``."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated

import typer

from methane_prediction.cli.evaluate import run_evaluate
from methane_prediction.cli.train import run_train
from methane_prediction.exceptions import MethaneError
from methane_prediction.logging_config import configure_logging

app = typer.Typer(
    help="Methane yield forecasting: train, evaluate and serve TCN / LSTM / RNN models.",
    no_args_is_help=True,
    add_completion=False,
)

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", help="Path to the YAML config.")]


def _fail(exc: MethaneError) -> typer.Exit:
    typer.secho(f"error: {exc}", fg=typer.colors.RED, err=True)
    return typer.Exit(code=1)


@app.command()
def train(
    config: ConfigOpt = Path("configs/default.yaml"),
    model: Annotated[
        list[str] | None, typer.Option("--model", "-m", help="Repeatable. Default: all models.")
    ] = None,
    max_series: Annotated[
        int | None, typer.Option(help="Use only N random series (quick smoke runs).")
    ] = None,
) -> None:
    """Train models, save bundles under artifacts/ and a comparison report under reports/."""
    try:
        run_train(config, model, max_series)
    except MethaneError as exc:
        raise _fail(exc) from exc


@app.command()
def evaluate(
    config: ConfigOpt = Path("configs/default.yaml"),
    model: Annotated[str, typer.Option("--model", "-m")] = "tcn",
    plot: Annotated[bool, typer.Option(help="Save a predicted-vs-actual PNG.")] = True,
) -> None:
    """Score a saved model on the held-out series recorded during training."""
    try:
        run_evaluate(config, model, plot)
    except MethaneError as exc:
        raise _fail(exc) from exc


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
) -> None:
    """Start the REST API (requires the `serve` extra)."""
    try:
        import uvicorn
    except ImportError as exc:
        typer.secho(
            "Install the API extras first: pip install -e '.[serve]'", fg=typer.colors.RED, err=True
        )
        raise typer.Exit(code=1) from exc
    uvicorn.run("methane_prediction.serving.app:app", host=host, port=port)


@app.callback(invoke_without_command=True)
def _main(
    show_version: Annotated[bool, typer.Option("--version", help="Show version and exit.")] = False,
) -> None:
    configure_logging(log_file="logs/app.log")
    if show_version:
        try:
            typer.echo(version("methane-prediction"))
        except PackageNotFoundError:
            typer.echo("unknown (package not installed)")
        raise typer.Exit()


if __name__ == "__main__":
    app()

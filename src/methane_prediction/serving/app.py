"""FastAPI service. Bundles are loaded once at start-up; requests only run inference."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from methane_prediction.exceptions import (
    ArtifactNotFoundError,
    DataValidationError,
    InvalidArtifactError,
)
from methane_prediction.inference.bundle import ModelBundle, load_all_bundles
from methane_prediction.serving.schemas import (
    ModelInfo,
    PredictRequest,
    PredictResponse,
)

ARTIFACT_DIR_ENV = "METHANE_ARTIFACT_DIR"


def _version() -> str:
    try:
        return version("methane-prediction")
    except PackageNotFoundError:
        return "0+unknown"


def _error(status: int, code: str, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": code, "detail": detail})


def create_app(artifact_dir: str | Path | None = None) -> FastAPI:
    directory = Path(artifact_dir or os.environ.get(ARTIFACT_DIR_ENV, "artifacts"))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.bundles = load_all_bundles(directory)  # fail fast if nothing is trained
        yield

    app = FastAPI(title="Methane Prediction API", version=_version(), lifespan=lifespan)

    @app.exception_handler(DataValidationError)
    async def _bad_input(_: Request, exc: DataValidationError) -> JSONResponse:
        return _error(422, "invalid_input", str(exc))

    @app.exception_handler(ArtifactNotFoundError)
    @app.exception_handler(InvalidArtifactError)
    async def _not_ready(_: Request, exc: Exception) -> JSONResponse:
        return _error(503, "model_unavailable", str(exc))

    def bundles_of(request: Request) -> dict[str, ModelBundle]:
        bundles: dict[str, ModelBundle] = request.app.state.bundles
        return bundles

    @app.get("/health")
    def health() -> dict[str, str]:
        """Liveness: the process is up."""
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request) -> dict[str, object]:
        """Readiness: models are loaded."""
        return {"status": "ready", "models": sorted(bundles_of(request))}

    @app.get("/v1/models", response_model=list[ModelInfo])
    def list_models(request: Request) -> list[ModelInfo]:
        return [
            ModelInfo(name=name, window_size=b.window, metrics=b.manifest.metrics)
            for name, b in sorted(bundles_of(request).items())
        ]

    @app.post("/v1/predict", response_model=PredictResponse)
    @app.post("/predict", response_model=PredictResponse, include_in_schema=False)
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        """Forecast methane (m³) for the day after the last supplied observation."""
        bundles = bundles_of(request)
        bundle = bundles.get(payload.model)
        if bundle is None:
            raise DataValidationError(
                f"Model {payload.model!r} is not loaded. Available: {sorted(bundles)}"
            )
        history = pd.DataFrame(
            [step.model_dump(exclude={"Crop", "Run_ID"}) for step in payload.sequence]
        )
        value = bundle.forecast_next_day(history)
        return PredictResponse(
            model=payload.model,
            predicted_methane_m3=value,
            forecast_day=int(history["Day"].max()) + 1,
            window_size=bundle.window,
        )

    return app


app = create_app()

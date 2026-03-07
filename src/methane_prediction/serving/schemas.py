"""Request / response contracts of the REST API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Timestep(BaseModel):
    """One observed day. Past methane is required because it is the strongest predictor."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    Crop: str | None = None  # informational only; the static covariates identify the crop
    Run_ID: int | None = None
    Day: int = Field(ge=0)
    Temperature_C: float
    pH: float
    VFA_mgL: float
    VS_percent: float
    CN_Ratio: float
    Lignin_percent: float
    Daily_Methane_m3: float = Field(ge=0.0)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(default="tcn", description="Name of a loaded model, see GET /v1/models")
    sequence: list[Timestep] = Field(min_length=1, description="Consecutive daily observations")

    @model_validator(mode="after")
    def _single_series(self) -> PredictRequest:
        for field in ("Crop", "Run_ID"):
            values = {
                getattr(step, field) for step in self.sequence if getattr(step, field) is not None
            }
            if len(values) > 1:
                raise ValueError(f"All timesteps must belong to one series, found several {field}")
        return self


class PredictResponse(BaseModel):
    model: str
    predicted_methane_m3: float
    forecast_day: int = Field(description="Day number the prediction refers to (last Day + 1)")
    window_size: int


class ModelInfo(BaseModel):
    name: str
    window_size: int
    metrics: dict[str, float]


class ErrorResponse(BaseModel):
    error: str
    detail: str

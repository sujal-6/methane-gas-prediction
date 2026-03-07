from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from methane_prediction.config import Settings
from methane_prediction.exceptions import ArtifactNotFoundError
from methane_prediction.serving.app import create_app
from tests.conftest import WINDOW

COLS = [
    "Crop", "Run_ID", "Day", "Temperature_C", "pH", "VFA_mgL",
    "VS_percent", "CN_Ratio", "Lignin_percent", "Daily_Methane_m3",
]  # fmt: skip


@pytest.fixture(scope="module")
def client(trained: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(trained.output.artifact_dir)) as c:
        yield c


@pytest.fixture
def sequence(synthetic_df: pd.DataFrame) -> list[dict[str, Any]]:
    one = synthetic_df[(synthetic_df["Crop"] == "crop_2") & (synthetic_df["Run_ID"] == 1)]
    return one.sort_values("Day").iloc[: WINDOW + 2][COLS].to_dict("records")


def test_health_and_readiness(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"status": "ready", "models": ["lstm", "rnn", "tcn"]}


def test_models_endpoint_reports_window_and_metrics(client: TestClient) -> None:
    body = client.get("/v1/models").json()
    assert [m["name"] for m in body] == ["lstm", "rnn", "tcn"]
    assert all(m["window_size"] == WINDOW and "R2" in m["metrics"] for m in body)


@pytest.mark.parametrize("model", ["tcn", "lstm", "rnn"])
def test_predict_returns_a_forecast(
    client: TestClient, sequence: list[dict[str, Any]], model: str
) -> None:
    r = client.post("/v1/predict", json={"model": model, "sequence": sequence})
    assert r.status_code == 200
    body = r.json()
    assert body["forecast_day"] == sequence[-1]["Day"] + 1
    assert body["predicted_methane_m3"] >= 0 and body["window_size"] == WINDOW


def test_legacy_path_still_works(client: TestClient, sequence: list[dict[str, Any]]) -> None:
    assert client.post("/predict", json={"model": "lstm", "sequence": sequence}).status_code == 200


def test_crop_and_run_id_are_optional(client: TestClient, sequence: list[dict[str, Any]]) -> None:
    bare = [{k: v for k, v in step.items() if k not in ("Crop", "Run_ID")} for step in sequence]
    assert client.post("/v1/predict", json={"sequence": bare, "model": "tcn"}).status_code == 200


def test_unseen_crop_is_accepted(client: TestClient, sequence: list[dict[str, Any]]) -> None:
    """The original API answered HTTP 500 for a crop it had not seen in training."""
    novel = [{**s, "Crop": "A brand new crop"} for s in sequence]
    assert client.post("/v1/predict", json={"model": "tcn", "sequence": novel}).status_code == 200


def test_too_short_history_is_422(client: TestClient, sequence: list[dict[str, Any]]) -> None:
    r = client.post("/v1/predict", json={"model": "tcn", "sequence": sequence[: WINDOW - 1]})
    assert r.status_code == 422 and r.json()["error"] == "invalid_input"


def test_unknown_model_is_422(client: TestClient, sequence: list[dict[str, Any]]) -> None:
    r = client.post("/v1/predict", json={"model": "gru", "sequence": sequence})
    assert r.status_code == 422 and "gru" in r.json()["detail"]


def test_gap_in_days_is_422(client: TestClient, sequence: list[dict[str, Any]]) -> None:
    gap = [dict(s) for s in sequence]
    gap[-2]["Day"] = 99
    assert client.post("/v1/predict", json={"model": "tcn", "sequence": gap}).status_code == 422


def test_mixed_series_is_422(client: TestClient, sequence: list[dict[str, Any]]) -> None:
    mixed = [dict(s) for s in sequence]
    mixed[0]["Run_ID"] = 99
    assert client.post("/v1/predict", json={"model": "tcn", "sequence": mixed}).status_code == 422


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "abc", None])
def test_non_finite_or_non_numeric_value_is_422(
    client: TestClient, sequence: list[dict[str, Any]], bad: Any
) -> None:
    broken = [dict(s) for s in sequence]
    broken[1]["pH"] = bad
    assert client.post("/v1/predict", json={"model": "tcn", "sequence": broken}).status_code == 422


def test_unknown_field_is_422(client: TestClient, sequence: list[dict[str, Any]]) -> None:
    extra = [{**s, "surprise": 1} for s in sequence]
    assert client.post("/v1/predict", json={"model": "tcn", "sequence": extra}).status_code == 422


def test_startup_fails_fast_without_trained_models(tmp_path: Any) -> None:
    with pytest.raises(ArtifactNotFoundError), TestClient(create_app(tmp_path / "empty")):
        pass

"""Streamlit dashboard. Run with: streamlit run src/methane_prediction/dashboard/app.py"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from methane_prediction.config import Settings, load_settings
from methane_prediction.constants import METHANE_SCALED, REQUIRED_INFERENCE_COLUMNS, SERIES_KEYS
from methane_prediction.data.windowing import make_windows
from methane_prediction.evaluation.metrics import evaluate
from methane_prediction.exceptions import MethaneError
from methane_prediction.inference.bundle import ModelBundle, load_all_bundles
from methane_prediction.training.pipeline import load_dataset, read_split_info

CONFIG_ENV = "METHANE_CONFIG"
DEFAULT_CONFIG = "configs/default.yaml"


@st.cache_resource
def get_settings(config_path: str) -> Settings:
    return load_settings(config_path)


@st.cache_resource
def get_bundles(artifact_dir: str) -> dict[str, ModelBundle]:
    return load_all_bundles(artifact_dir)


@st.cache_data
def get_dataset(path: str) -> pd.DataFrame:
    return load_dataset(path)


@st.cache_data
def get_comparison(report_dir: str) -> dict[str, dict[str, float]]:
    path = Path(report_dir) / "model_comparison.json"
    if not path.is_file():
        return {}
    loaded: dict[str, dict[str, float]] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


@st.cache_data
def get_split_info(report_dir: str) -> dict[str, Any] | None:
    return read_split_info(report_dir)


def partition_of(split: dict[str, Any] | None, crop: str, run_id: int) -> str:
    if split is None:
        return "unknown"
    for name in ("test", "val", "train"):
        if [crop, run_id] in split[name]:
            return name
    return "unknown"


def overview_tab(report_dir: str) -> None:
    st.subheader("Held-out model comparison")
    comparison = get_comparison(report_dir)
    if not comparison:
        st.info("No comparison report found. Run `methane train` first.")
        return
    table = pd.DataFrame(comparison).T.reset_index().rename(columns={"index": "Model"})
    st.dataframe(table)
    st.caption(
        "Metrics are computed on experiments never seen during training. "
        "PERSISTENCE predicts tomorrow = today; a useful model must beat it."
    )


def series_tab(
    df: pd.DataFrame, bundles: dict[str, ModelBundle], split: dict[str, Any] | None
) -> None:
    st.subheader("Series analysis")
    crop = st.selectbox("Crop", sorted(df["Crop"].unique().tolist()))
    runs = sorted(df.loc[df["Crop"] == crop, "Run_ID"].unique().tolist())
    run_id = int(st.selectbox("Run_ID", runs))
    partition = partition_of(split, str(crop), run_id)
    if partition == "test":
        st.success("This series is in the held-out test set.")
    else:
        st.warning(
            f"This series was part of the **{partition}** data: scores here are optimistic. "
            "Choose a held-out series for an honest view."
        )

    series = df[(df["Crop"] == crop) & (df["Run_ID"] == run_id)]
    cols = st.columns(len(bundles))
    chart: dict[str, Any] = {}
    for column, (name, bundle) in zip(cols, sorted(bundles.items()), strict=True):
        windows = make_windows(
            bundle.preprocessor.transform(series),
            window=bundle.window,
            features=bundle.manifest.features,
            target=METHANE_SCALED,
            series_keys=SERIES_KEYS,
        )
        actual = bundle.preprocessor.inverse_target(windows.y)
        predicted = bundle.predict_windows(windows.X)  # one batched forward pass
        chart.setdefault("Actual", actual)
        chart[name.upper()] = predicted
        with column:
            st.markdown(f"**{name.upper()}**")
            st.json(evaluate(actual, predicted))
    st.line_chart(pd.DataFrame(chart))


def interactive_tab(bundles: dict[str, ModelBundle]) -> None:
    st.subheader("Forecast the next day")
    name = st.selectbox("Model", sorted(bundles))
    if name is None:
        return
    bundle = bundles[name]
    st.write(
        f"Upload a CSV with at least {bundle.window} consecutive days and columns: "
        f"{', '.join(REQUIRED_INFERENCE_COLUMNS)}."
    )
    uploaded = st.file_uploader("History CSV", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV to run a prediction.")
        return
    try:
        value = bundle.forecast_next_day(pd.read_csv(uploaded))
    except MethaneError as exc:
        st.error(str(exc))
        return
    st.success(f"Predicted methane for the next day: **{value:.5f} m³**")


def main() -> None:
    st.set_page_config(page_title="Methane Gas Prediction Dashboard", layout="wide")
    st.title("Methane Gas Prediction From Crops")
    st.markdown("Benchmark of **TCN**, **LSTM** and **RNN** for next-day methane forecasting.")

    try:
        settings = get_settings(os.environ.get(CONFIG_ENV, DEFAULT_CONFIG))
        report_dir = str(settings.output.report_dir)
        bundles = get_bundles(str(settings.output.artifact_dir))
        df = get_dataset(str(settings.data.raw_path))
    except MethaneError as exc:
        st.error(str(exc))
        st.stop()
        return

    overview, per_series, interactive = st.tabs(["Overview", "Series analysis", "Interactive"])
    with overview:
        overview_tab(report_dir)
    with per_series:
        series_tab(df, bundles, get_split_info(report_dir))
    with interactive:
        interactive_tab(bundles)


if __name__ == "__main__":
    main()

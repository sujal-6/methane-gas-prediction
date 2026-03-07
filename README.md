# Methane Gas Prediction From Crops

End-to-end machine learning system to predict **daily methane production (m³)** from crop-based anaerobic digestion using time-series deep learning. The pipeline uses a **Temporal Convolutional Network (TCN)** as the primary model and benchmarks it against **LSTM** and a vanilla **RNN**.

---

## Project Overview

- **Goal:** Forecast the next day's methane output from the previous days of a digestion run.
- **Models:** TCN (primary), LSTM, RNN, trained and compared through one shared pipeline.
- **Outputs:** Self-describing model bundles, held-out evaluation metrics, a comparison report, a REST API and a Streamlit dashboard.

---

## Dataset

| Item | Description |
|------|-------------|
| **Location** | `data/raw/methane_gas_from_different_crops.csv` |
| **Shape** | 120,000 rows: 100 crops × 30 runs × 40 days |
| **Type** | Multivariate daily time series |

**Columns**

- `Crop`, `Run_ID`, `Day`
- `Temperature_C`, `pH`, `VFA_mgL` (change from day to day)
- `VS_percent`, `CN_Ratio`, `Lignin_percent` (constant for a given crop)
- `Daily_Methane_m3` (target)

**One experiment is identified by `Crop` and `Run_ID` together.** `Run_ID` runs from 0 to 29 and is reused by every crop, so it cannot identify a series on its own.

---

## Project Structure

```
methane-gas-prediction/
├── configs/
│   └── default.yaml            # data, training and model settings
├── data/
│   ├── raw/                    # source CSV
│   └── processed/              # generated, not tracked
├── artifacts/                  # trained model bundles (generated, not tracked)
├── reports/                    # comparison + per-model reports (generated, not tracked)
├── logs/                       # log files (generated, not tracked)
├── src/methane_prediction/
│   ├── config.py               # typed, validated configuration
│   ├── constants.py            # column names and feature layout
│   ├── exceptions.py           # domain errors
│   ├── logging_config.py
│   ├── reproducibility.py      # seeding
│   ├── data/                   # preprocessing, windowing, splits
│   ├── models/                 # tcn, lstm, rnn, registry
│   ├── training/               # trainer, pipeline
│   ├── evaluation/             # metrics, plots, report
│   ├── inference/              # predictor, bundle (save / load)
│   ├── monitoring/             # drift checks
│   ├── serving/                # FastAPI app and schemas
│   ├── dashboard/              # Streamlit app
│   └── cli/                    # `methane` command
├── tests/
├── pyproject.toml
└── README.md
```

---

## Installation

Python 3.10 or newer.

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS

pip install -e ".[serve,dashboard,dev]"
pre-commit install
```

Extras: `serve` (REST API), `dashboard` (Streamlit), `dev` (tests, linting, type checking).

---

## Usage

All commands run from the repository root and read `configs/default.yaml` unless `--config` is given.

### 1. Train and compare models

```bash
methane train
methane train --model tcn --model lstm     # a subset
methane train --max-series 600             # quick smoke run on 600 random series
```

- Splits **whole experiments** into train / validation / test before any windowing
- Fits the preprocessor on the training experiments only
- Trains with validation loss, early stopping and best-epoch restore
- Scores each model on the held-out experiments, next to a **persistence baseline** (tomorrow = today)
- Writes one bundle per model to `artifacts/<model>/` and `reports/model_comparison.json`, `reports/split.json`

### 2. Evaluate a saved model

```bash
methane evaluate --model tcn
```

Scores the model on the exact held-out experiments recorded at training time and writes `reports/<MODEL>_report.json` and `reports/<model>_predictions.png`.

### 3. Run the REST API

```bash
methane serve --host 0.0.0.0 --port 8000
```

The service loads every bundle in `artifacts/` once at start-up and refuses to start if there is none. Set `METHANE_ARTIFACT_DIR` to use another folder.

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness |
| GET | `/ready` | Readiness and loaded models |
| GET | `/v1/models` | Window size and test metrics per model |
| POST | `/v1/predict` | Next-day forecast (`/predict` still works) |

### 4. Run the Streamlit dashboard

```bash
streamlit run src/methane_prediction/dashboard/app.py
```

- **Overview:** held-out comparison table including the persistence baseline
- **Series analysis:** choose a crop and run; actual vs predicted curves, with a notice when the series was part of training data
- **Interactive:** upload a CSV history and get a next-day forecast

Set `METHANE_CONFIG` to use a config other than `configs/default.yaml`.

---

## Configuration

Edit `configs/default.yaml`. Unknown keys and wrong types are rejected at start-up.

| Section | Key | Description |
|---------|-----|-------------|
| `data` | `raw_path` | Path to the raw CSV |
| `data` | `window_size` | Days of history per sample (default 14) |
| `data` | `test_split`, `val_split` | Fractions of experiments held out |
| `data` | `split_by` | `series` for unseen experiments, `crop` for unseen crops |
| `training` | `batch_size`, `epochs`, `learning_rate`, `patience`, `seed` | Training settings |
| `models` | `tcn`: `channels`, `kernel_size`, `dropout` | TCN architecture |
| `models` | `lstm`, `rnn`: `hidden_size` | Recurrent model size |
| `output` | `artifact_dir`, `report_dir` | Where bundles and reports are written |

---

## API: `/v1/predict`

The model forecasts the day after the last observation, so **each timestep must include the observed `Daily_Methane_m3`**. Send at least `window_size` consecutive days; the last `window_size` rows are used. `Crop` and `Run_ID` are optional and ignored by the model.

**Request**

```json
{
  "model": "lstm",
  "sequence": [
    {
      "Crop": "Maize",
      "Run_ID": 0,
      "Day": 1,
      "Temperature_C": 35.0,
      "pH": 7.2,
      "VFA_mgL": 1200,
      "VS_percent": 90.9,
      "CN_Ratio": 78.56,
      "Lignin_percent": 15.18,
      "Daily_Methane_m3": 0.000005
    }
  ]
}
```

The example shows one timestep; repeat the object for at least 14 consecutive days.

**Response**

Example response for the first 14 days of Maize, `Run_ID` 0, taken from the CSV by the Python snippet below. Your values will differ after your own training run.

```json
{
  "model": "lstm",
  "predicted_methane_m3": 0.01055,
  "forecast_day": 15,
  "window_size": 14
}
```

Invalid input (too few days, gaps in `Day`, non-numeric or non-finite values, several series in one request, unknown model) returns **422** with `{"error": "invalid_input", "detail": "..."}`. Missing or unreadable bundles return **503**.

**Calling the API from Python**

```python
import json
import urllib.request

import pandas as pd

df = pd.read_csv("data/raw/methane_gas_from_different_crops.csv")
series = df[(df["Crop"] == "Maize") & (df["Run_ID"] == 0)].sort_values("Day")
history = series.iloc[:14].drop(columns=["Crop", "Run_ID"])

request = urllib.request.Request(
    "http://127.0.0.1:8000/v1/predict",
    data=json.dumps({"model": "lstm", "sequence": history.to_dict("records")}).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request) as response:
    print(json.load(response))
```

---

## Evaluation

| Metric | Description |
|--------|-------------|
| **RMSE** | Root mean squared error (m³) |
| **MAE** | Mean absolute error (m³) |
| **R²** | Coefficient of determination |
| **WAPE** | Sum of absolute errors divided by sum of absolute actuals |
| **SMAPE** | Symmetric mean absolute percentage error, as a fraction |

MAPE was replaced by WAPE and SMAPE because the target contains exact zeros, which makes MAPE infinite.

**Protocol.** Scores are computed on experiments the model never saw. The `PERSISTENCE` row in `reports/model_comparison.json` predicts that tomorrow equals today; a model is only useful if it beats that row. Predictions are clipped at 0 m³.

---

## Model bundles

Each `artifacts/<model>/` folder contains:

| File | Content |
|------|---------|
| `manifest.json` | Architecture name and hyper-parameters, feature list, window size, test metrics, library versions |
| `weights.pt` | Network weights, loaded with `weights_only=True` |
| `preprocessor.json` | Training-set means, standard deviations and medians (plain JSON, no pickle) |

The API and dashboard rebuild the network from the manifest, so changing the config can no longer silently mismatch saved weights.

---

## Development

```bash
make lint        # ruff check + format check
make typecheck   # mypy (strict)
make test        # pytest with coverage
```

Pre-commit runs ruff and mypy on every commit; CI runs lint, tests on Python 3.10 to 3.12, and a dependency audit.

---

## Reproducibility

- `training.seed` seeds Python, NumPy and PyTorch; the split is derived from the same seed.
- Dependencies and tool settings live in `pyproject.toml`.
- Every bundle records the PyTorch and package versions used to create it.
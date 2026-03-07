"""Single source of truth for column names and the model feature layout."""

from __future__ import annotations

TARGET = "Daily_Methane_m3"
CROP = "Crop"
RUN_ID = "Run_ID"
DAY = "Day"

# One experiment (series) is identified by BOTH keys: Run_ID alone is shared by 100 crops.
SERIES_KEYS: tuple[str, ...] = (CROP, RUN_ID)

TIME_VARYING: tuple[str, ...] = ("Temperature_C", "pH", "VFA_mgL")
# Constant within every series (and identical for every run of the same crop).
STATIC_PER_SERIES: tuple[str, ...] = ("VS_percent", "CN_Ratio", "Lignin_percent")
NUMERIC_FEATURES: tuple[str, ...] = (*TIME_VARYING, *STATIC_PER_SERIES)

# Columns created by DataPreprocessor.transform
DAY_SCALED = "Day_scaled"
METHANE_SCALED = "Methane_scaled"

# What the neural networks see at every time step, in this order.
MODEL_FEATURES: tuple[str, ...] = (*NUMERIC_FEATURES, DAY_SCALED, METHANE_SCALED)
METHANE_FEATURE_INDEX: int = MODEL_FEATURES.index(METHANE_SCALED)

REQUIRED_TRAINING_COLUMNS: tuple[str, ...] = (*SERIES_KEYS, DAY, *NUMERIC_FEATURES, TARGET)
# Inference needs the recent methane history too, but not the series keys.
REQUIRED_INFERENCE_COLUMNS: tuple[str, ...] = (DAY, *NUMERIC_FEATURES, TARGET)

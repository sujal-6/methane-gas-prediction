"""Single place that maps a model name to its constructor."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch.nn as nn

from methane_prediction.exceptions import UnknownModelError
from methane_prediction.models.lstm import LSTMModel
from methane_prediction.models.rnn import RNNModel
from methane_prediction.models.tcn import TCN

MODELS: dict[str, Callable[..., nn.Module]] = {
    "tcn": TCN,
    "lstm": LSTMModel,
    "rnn": RNNModel,
}


def available_models() -> list[str]:
    return sorted(MODELS)


def build_model(name: str, *, num_features: int, params: Mapping[str, Any]) -> nn.Module:
    """Instantiate a registered model. ``params`` are the hyper-parameters from the config."""
    try:
        factory = MODELS[name]
    except KeyError:
        raise UnknownModelError(name, available_models()) from None
    return factory(num_features=num_features, **params)

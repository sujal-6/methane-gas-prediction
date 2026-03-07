from __future__ import annotations

import numpy as np
import pytest
import torch

from methane_prediction.exceptions import UnknownModelError
from methane_prediction.models.registry import available_models, build_model
from methane_prediction.models.tcn import TCN
from methane_prediction.reproducibility import set_seed
from methane_prediction.training.trainer import train_model

PARAMS = {"tcn": {"channels": [8, 8]}, "lstm": {"hidden_size": 8}, "rnn": {"hidden_size": 8}}


@pytest.mark.parametrize("name", ["tcn", "lstm", "rnn"])
def test_every_model_maps_a_window_to_one_value(name: str) -> None:
    model = build_model(name, num_features=8, params=PARAMS[name])
    assert model(torch.randn(4, 14, 8)).shape == (4, 1)


def test_registry_lists_models_and_rejects_unknown() -> None:
    assert available_models() == ["lstm", "rnn", "tcn"]
    with pytest.raises(UnknownModelError, match="gru"):
        build_model("gru", num_features=8, params={})


def test_tcn_convolutions_are_causal() -> None:
    """Changing a future time step must not change any earlier activation."""
    set_seed(0)
    net = TCN(num_features=3, channels=[4, 4]).eval().network
    x = torch.randn(1, 3, 12)
    y = x.clone()
    y[:, :, 8:] += 5.0  # perturb steps 8..11 only
    with torch.no_grad():
        assert torch.allclose(net(x)[:, :, :8], net(y)[:, :, :8], atol=1e-6)
        assert not torch.allclose(net(x)[:, :, 8:], net(y)[:, :, 8:])


def test_set_seed_makes_initialisation_reproducible() -> None:
    set_seed(3)
    a = build_model("lstm", num_features=4, params={"hidden_size": 4}).state_dict()
    set_seed(3)
    b = build_model("lstm", num_features=4, params={"hidden_size": 4}).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def _toy_problem(n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 6, 3)).astype(np.float32)
    return X, X[:, -1, 0].copy()  # the target is simply the last value of feature 0


def test_training_reduces_loss_and_leaves_model_in_eval_on_cpu() -> None:
    X, y = _toy_problem()
    set_seed(0)
    model = build_model("lstm", num_features=3, params={"hidden_size": 16})
    history = train_model(
        model, X[:300], y[:300], X[300:], y[300:], epochs=25, lr=0.01, batch_size=32, patience=25
    )
    assert history.val_loss[-1] < history.val_loss[0] * 0.5
    assert not model.training  # the original code left the model in train mode
    assert next(model.parameters()).device.type == "cpu"


def test_early_stopping_restores_the_best_epoch() -> None:
    X, y = _toy_problem()
    set_seed(0)
    model = build_model("rnn", num_features=3, params={"hidden_size": 8})
    history = train_model(
        model, X[:300], y[:300], X[300:], y[300:], epochs=200, lr=0.05, batch_size=32, patience=2
    )
    assert history.epochs_run < 200
    assert history.val_loss[history.best_epoch - 1] == min(history.val_loss)
    with torch.inference_mode():
        restored = torch.nn.functional.mse_loss(
            model(torch.from_numpy(X[300:])).view(-1), torch.from_numpy(y[300:])
        )
    assert restored.item() == pytest.approx(min(history.val_loss), rel=1e-4)


def test_last_batch_of_size_one_does_not_break_training() -> None:
    """`.squeeze()` in the original loop collapsed a final batch of size 1 to a scalar."""
    X, y = _toy_problem(33)  # 33 train rows with batch_size 32 -> last batch has 1 row
    model = build_model("lstm", num_features=3, params={"hidden_size": 4})
    history = train_model(model, X, y, X[:10], y[:10], epochs=1, batch_size=32)
    assert history.epochs_run == 1

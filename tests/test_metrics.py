from __future__ import annotations

import numpy as np
import pytest

from methane_prediction.evaluation.metrics import evaluate


def test_perfect_prediction() -> None:
    y = np.array([0.0, 0.01, 0.02])
    m = evaluate(y, y)
    assert m["RMSE"] == 0 and m["MAE"] == 0 and m["R2"] == 1 and m["WAPE"] == 0


def test_metrics_stay_finite_when_targets_are_zero() -> None:
    """The original MAPE returned inf here."""
    m = evaluate(np.array([0.0, 0.0, 1e-3]), np.array([1e-4, 0.0, 2e-3]))
    assert all(np.isfinite(v) for v in m.values())


def test_all_zero_target_does_not_divide_by_zero() -> None:
    m = evaluate(np.zeros(4), np.full(4, 1e-3))
    assert np.isfinite(m["WAPE"]) and np.isfinite(m["SMAPE"])


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        evaluate(np.zeros(3), np.zeros(4))


def test_known_values() -> None:
    m = evaluate(np.array([1.0, 3.0]), np.array([2.0, 2.0]))
    assert m["RMSE"] == pytest.approx(1.0)
    assert m["MAE"] == pytest.approx(1.0)
    assert m["WAPE"] == pytest.approx(0.5)

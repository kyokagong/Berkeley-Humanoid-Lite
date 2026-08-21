from __future__ import annotations

import numpy as np

from scripts.vla.evaluate_openpi_batch import (
    compute_masked_action_metrics,
    evaluate_s0_numeric_gate,
    select_window_indices,
)


def test_masked_metrics_ignore_padding_and_keep_joint_order():
    target = np.zeros((2, 10, 10), dtype=np.float32)
    prediction = target.copy()
    prediction[:, :, 0] = 0.01
    prediction[:, :, 5] = 0.02
    prediction[:, 8:] = 1.0e6
    valid = np.ones((2, 10, 10), dtype=bool)
    valid[:, 8:] = False

    metrics = compute_masked_action_metrics(prediction, target, valid)

    assert np.isclose(metrics["first_action_mae_rad"], 0.003)
    assert np.isclose(metrics["first_5_step_mae_rad"], 0.003)
    assert np.isclose(metrics["per_joint_mae_rad"][0], 0.01)
    assert np.isclose(metrics["per_joint_mae_rad"][5], 0.02)
    assert np.isclose(metrics["pad_fraction"], 0.2)
    assert metrics["non_finite_count"] == 0


def test_metrics_count_non_finite_predictions_without_returning_nan():
    target = np.zeros((1, 10, 10), dtype=np.float32)
    prediction = target.copy()
    prediction[0, 0, 3] = np.nan
    valid = np.ones_like(prediction, dtype=bool)

    metrics = compute_masked_action_metrics(prediction, target, valid)

    assert metrics["non_finite_count"] == 1
    assert np.isfinite(metrics["first_action_mae_rad"])


def test_fixed_window_selection_is_deterministic_and_unique():
    first = select_window_indices(dataset_size=785, samples=128, seed=0)
    second = select_window_indices(dataset_size=785, samples=128, seed=0)

    np.testing.assert_array_equal(first, second)
    assert len(first) == len(set(first.tolist())) == 128


def test_s0_numeric_gate_requires_every_threshold():
    training = {"loss_reduction_fraction": 0.91, "loss_non_finite_count": 0, "grad_non_finite_count": 0}
    trained = {
        "first_action_mae_rad": 0.019,
        "first_5_step_mae_rad": 0.029,
        "non_finite_count": 0,
    }

    passed = evaluate_s0_numeric_gate(training, trained)
    failed = evaluate_s0_numeric_gate(training, {**trained, "first_action_mae_rad": 0.021})

    assert passed["passed"] is True
    assert passed["checks"]["loss_reduction"]["passed"] is True
    assert failed["passed"] is False
    assert failed["checks"]["first_action_mae_rad"]["passed"] is False

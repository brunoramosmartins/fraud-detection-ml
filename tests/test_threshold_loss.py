import numpy as np
import pytest

from src.models.metrics import approve_all_baseline_loss, expected_loss
from src.models.threshold_loss import (
    bootstrap_totals,
    compare_thresholds,
    loss_by_group,
    percentile_ci,
)


def _sample(n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    proba = rng.uniform(size=n)
    y = (rng.uniform(size=n) < proba * 0.2).astype(int)
    amount = rng.uniform(1, 300, size=n)
    day = rng.integers(0, 10, size=n)
    return y, proba, amount, day


def test_loss_by_group_hand_computed():
    y = np.array([1, 1, 0, 0])
    proba = np.array([0.9, 0.1, 0.8, 0.2])
    amount = np.array([100.0, 40.0, 10.0, 20.0])
    day = np.array([1, 2, 1, 2])
    out = loss_by_group(y, proba, amount, 5.0, day, np.array([0.5, 2.0]))
    # Day 1: one false alarm. Day 2: one missed fraud. Above 1: every fraud is missed.
    np.testing.assert_allclose(out, [[5.0, 100.0], [40.0, 40.0]])


def test_group_totals_match_expected_loss():
    y, proba, amount, day = _sample()
    thresholds = np.array([0.003, 0.5, 2.0])
    totals = loss_by_group(y, proba, amount, 5.0, day, thresholds).sum(axis=0)
    expected = [expected_loss(y, proba, amount, 5.0, t) for t in thresholds]
    np.testing.assert_allclose(totals, expected)
    assert totals[2] == pytest.approx(approve_all_baseline_loss(y, amount))


def test_bootstrap_of_identical_groups_has_no_spread():
    totals = bootstrap_totals(np.full((8, 2), 3.0), np.random.default_rng(0), n_boot=50)
    assert totals.shape == (50, 2)
    np.testing.assert_allclose(totals, 24.0)


def test_percentile_ci_is_95_percent():
    assert percentile_ci(np.arange(1001)) == pytest.approx([25.0, 975.0])


def test_compare_thresholds_interval_contains_estimate():
    y, proba, amount, day = _sample()
    per_day = loss_by_group(y, proba, amount, 5.0, day, np.array([0.1, 0.5, 2.0]))
    result = compare_thresholds(per_day, np.random.default_rng(0), n_boot=2000)
    assert result["n_groups"] == 10
    for key, value in result.items():
        if key == "n_groups":
            continue
        estimate, (low, high) = value
        assert low <= estimate <= high


def test_compare_thresholds_rejects_wrong_number_of_columns():
    with pytest.raises(ValueError, match="3 columns"):
        compare_thresholds(np.ones((4, 2)), np.random.default_rng(0))

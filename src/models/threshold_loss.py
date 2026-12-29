"""Uncertainty of the expected monetary loss at fixed decision thresholds.

The loss is the one in :mod:`src.models.metrics`: a missed fraud costs the
transaction amount and a flagged legitimate transaction costs ``c_fp``. Here it
is summed per group (a calendar day, for example), so that whole groups can be
resampled. Transactions on the same day are not independent, and resampling them
one by one would give intervals that are too narrow.
"""

from typing import Dict, List

import numpy as np


def loss_by_group(
    y_true: np.ndarray,
    proba: np.ndarray,
    amount: np.ndarray,
    c_fp: float,
    group: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """Sum the expected monetary loss per group and threshold.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth binary labels (1 = fraud, 0 = legitimate).
    proba : np.ndarray
        Model scores.
    amount : np.ndarray
        Transaction amounts, used as the false-negative cost.
    c_fp : float
        Fixed cost per false positive.
    group : np.ndarray
        Group label of each transaction.
    thresholds : np.ndarray
        Thresholds to evaluate. A value above 1 flags nothing, which is the
        approve-all policy.

    Returns
    -------
    np.ndarray
        Losses with shape ``(n_groups, n_thresholds)``, groups in sorted order.
    """
    _, idx = np.unique(group, return_inverse=True)
    out = np.empty((idx.max() + 1, len(thresholds)))
    for j, threshold in enumerate(thresholds):
        flagged = proba >= threshold
        loss = np.where(y_true == 1, np.where(flagged, 0.0, amount), flagged * c_fp)
        out[:, j] = np.bincount(idx, weights=loss)
    return out


def bootstrap_totals(
    per_group: np.ndarray, rng: np.random.Generator, n_boot: int = 10_000
) -> np.ndarray:
    """Resample whole groups with replacement and return the total losses.

    Parameters
    ----------
    per_group : np.ndarray
        Output of :func:`loss_by_group`.
    rng : np.random.Generator
        Source of randomness.
    n_boot : int
        Number of resamples.

    Returns
    -------
    np.ndarray
        Totals with shape ``(n_boot, n_thresholds)``.
    """
    n = len(per_group)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=n_boot)
    return weights @ per_group


def percentile_ci(values: np.ndarray) -> List[float]:
    """Return the 95% percentile interval of the resampled values."""
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def compare_thresholds(
    per_group: np.ndarray, rng: np.random.Generator, n_boot: int = 10_000
) -> Dict[str, object]:
    """Compare the cost-based threshold with the default and with approve-all.

    Parameters
    ----------
    per_group : np.ndarray
        Output of :func:`loss_by_group` with exactly three columns: the
        cost-based threshold, the default threshold and approve-all.
    rng : np.random.Generator
        Source of randomness.
    n_boot : int
        Number of resamples.

    Returns
    -------
    Dict[str, object]
        Number of groups and, for each quantity, ``[estimate, [low, high]]``.

    Raises
    ------
    ValueError
        If ``per_group`` does not have three columns.
    """
    if per_group.shape[1] != 3:
        raise ValueError(f"Expected 3 columns, got {per_group.shape[1]}")
    cost, default, approve_all = per_group.sum(axis=0)
    b_cost, b_default, b_approve_all = bootstrap_totals(per_group, rng, n_boot).T
    return {
        "n_groups": len(per_group),
        "loss_cost": [float(cost), percentile_ci(b_cost)],
        "loss_default": [float(default), percentile_ci(b_default)],
        "loss_approve_all": [float(approve_all), percentile_ci(b_approve_all)],
        "default_minus_cost": [float(default - cost), percentile_ci(b_default - b_cost)],
        "cut_vs_default": [float(1 - cost / default), percentile_ci(1 - b_cost / b_default)],
        "cut_vs_approve_all": [
            float(1 - cost / approve_all),
            percentile_ci(1 - b_cost / b_approve_all),
        ],
        "default_cut_vs_approve_all": [
            float(1 - default / approve_all),
            percentile_ci(1 - b_default / b_approve_all),
        ],
    }

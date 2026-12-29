"""Expected loss by threshold for the served model, with 95% intervals.

Scores the temporal validation split and compares the cost-based threshold with
the default 0.5 and with approving everything.

Rules fixed before looking at the result:

- the loss is the project's own: a missed fraud costs the transaction amount and
  a flagged legitimate transaction costs ``c_fp``;
- the 95% interval resamples whole days; resampling by week and by transaction is
  reported next to it, for comparison only;
- the choice of threshold is tested out of sample: chosen on the first half of the
  days, measured on the second half.

Added after seeing the result: the break-even cost per false alarm and the best
threshold for other costs.

Usage (from the repository root, with the Kaggle files in ``data/raw/`` and a
trained model in ``artifacts/models/``):

    python scripts/threshold_loss_curve.py
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import yaml

from src.data.loader import load_full_training_dataset
from src.data.split import temporal_train_val_split
from src.models.metrics import threshold_sweep
from src.models.threshold_loss import (
    bootstrap_totals,
    compare_thresholds,
    loss_by_group,
    percentile_ci,
)
from src.utils.config import ARTIFACTS_DIR, DATA_PATH, MODELS_DIR, RANDOM_STATE

DEFAULT_THRESHOLD = 0.5
APPROVE_ALL = 2.0  # no score reaches it, so nothing is flagged
SECONDS_PER_DAY = 86_400
OTHER_COSTS = (1.0, 5.0, 10.0, 20.0, 50.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Expected loss by threshold.")
    parser.add_argument("--model-glob", default="lgbm_v2_*.pkl")
    parser.add_argument("--config", default="configs/model_lgbm_v2.yml")
    parser.add_argument(
        "--out", type=Path, default=ARTIFACTS_DIR / "evaluation" / "threshold_loss_curve.json"
    )
    return parser.parse_args()


def rounded(value: object) -> object:
    """Round floats for the report: 2 decimals above 1, 4 decimals below."""
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    if isinstance(value, float):
        return round(value, 2 if abs(value) > 1 else 4)
    return value


def flag_counts(
    y: np.ndarray, proba: np.ndarray, amount: np.ndarray, c_fp: float, threshold: float
) -> dict:
    """Describe what a threshold flags and what it misses."""
    flagged = proba >= threshold
    missed = (y == 1) & ~flagged
    return {
        "threshold": threshold,
        "flagged": int(flagged.sum()),
        "flagged_legit_share": float(flagged[y == 0].mean()),
        "frauds_missed": int(missed.sum()),
        "fraud_amount_missed": float(amount[missed].sum()),
        "false_alarm_cost": float(c_fp * flagged[y == 0].sum()),
        "recall": float(flagged[y == 1].mean()),
        "precision": float(y[flagged].mean()),
    }


def transaction_bootstrap(
    y: np.ndarray,
    proba: np.ndarray,
    amount: np.ndarray,
    c_fp: float,
    thresholds: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Resample single transactions, with Poisson weights in batches."""
    losses = np.stack(
        [
            np.where(y == 1, np.where(proba >= t, 0.0, amount), (proba >= t) * c_fp)
            for t in thresholds
        ],
        axis=1,
    ).astype(np.float32)
    batches = [rng.poisson(1.0, (50, len(y))).astype(np.float32) @ losses for _ in range(20)]
    return np.concatenate(batches)


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    c_fp = float(config.get("c_fp", 5.0))

    model_files = sorted(MODELS_DIR.glob(args.model_glob))
    if not model_files:
        raise FileNotFoundError(f"No artifact matching {args.model_glob} in {MODELS_DIR}")
    model_path = model_files[-1]
    meta = json.loads(
        model_path.with_name(model_path.stem + "_meta.json").read_text(encoding="utf-8")
    )
    print(f"Artifact : {model_path.name}")

    df = load_full_training_dataset(DATA_PATH)
    _, val, _, y_val, val_amount = temporal_train_val_split(
        df,
        split_quantile=config.get("split_quantile", 0.8),
        target_col="isFraud",
        time_col="TransactionDT",
        amount_col="TransactionAmt",
    )
    y = y_val.to_numpy()
    amount = val_amount.to_numpy()
    proba = joblib.load(model_path).predict_proba(val[meta["feature_list"]])[:, 1]
    day = val["TransactionDT"].to_numpy() // SECONDS_PER_DAY

    best_t, best_loss, grid, losses = threshold_sweep(y, proba, amount, c_fp)
    # The sweep builds the grid by repeated addition: 0.003 comes with float noise.
    best_t = round(best_t, 4)
    three = np.array([best_t, DEFAULT_THRESHOLD, APPROVE_ALL])
    rng = np.random.default_rng(RANDOM_STATE)

    by_transaction = transaction_bootstrap(y, proba, amount, c_fp, three, rng)
    per_day = loss_by_group(y, proba, amount, c_fp, day, three)
    by_day = compare_thresholds(per_day, rng)
    per_week = loss_by_group(y, proba, amount, c_fp, (day - day.min()) // 7, three)
    by_week = compare_thresholds(per_week, rng)

    # Out of sample: choose on the first half of the days, measure on the second.
    early = day < np.median(np.unique(day))
    late = ~early
    t_early = threshold_sweep(y[early], proba[early], amount[early], c_fp)[0]
    per_late_day = loss_by_group(
        y[late], proba[late], amount[late], c_fp, day[late],
        np.array([t_early, DEFAULT_THRESHOLD, APPROVE_ALL]),
    )
    out_of_sample = {
        "days_early": int(len(np.unique(day[early]))),
        "days_late": int(len(np.unique(day[late]))),
        "threshold_chosen_early": float(t_early),
        **compare_thresholds(per_late_day, rng),
    }

    curve_by_day = loss_by_group(y, proba, amount, c_fp, day, grid)
    best_threshold_ci = percentile_ci(grid[bootstrap_totals(curve_by_day, rng).argmin(axis=1)])
    band = np.percentile(bootstrap_totals(curve_by_day, rng), [2.5, 97.5], axis=0)

    at_cost = flag_counts(y, proba, amount, c_fp, best_t)
    at_default = flag_counts(y, proba, amount, c_fp, DEFAULT_THRESHOLD)
    extra_false_alarms = (at_cost["false_alarm_cost"] - at_default["false_alarm_cost"]) / c_fp
    break_even = (
        at_default["fraud_amount_missed"] - at_cost["fraud_amount_missed"]
    ) / extra_false_alarms

    by_false_alarm_cost = []
    for cost in OTHER_COSTS:
        t, loss, _, _ = threshold_sweep(y, proba, amount, cost)
        at_half = threshold_sweep(y, proba, amount, cost, [DEFAULT_THRESHOLD])[1]
        by_false_alarm_cost.append(
            {"c_fp": cost, "best_threshold": t, "cut_vs_default": 1 - loss / at_half}
        )

    report = rounded(
        {
            "artifact": model_path.name,
            "transactions": len(y),
            "frauds": int(y.sum()),
            "days": int(len(np.unique(day))),
            "c_fp": c_fp,
            "mean_fraud_amount": float(amount[y == 1].mean()),
            "training_run": {
                key: meta["metrics"][key]
                for key in ("best_threshold", "best_loss", "baseline_loss")
            },
            "at_cost_threshold": at_cost,
            "at_default_threshold": at_default,
            "by_day": by_day,
            "by_week": by_week,
            "by_transaction_ci": {
                "loss_cost": percentile_ci(by_transaction[:, 0]),
                "loss_default": percentile_ci(by_transaction[:, 1]),
                "default_minus_cost": percentile_ci(by_transaction[:, 1] - by_transaction[:, 0]),
            },
            "best_threshold_ci": best_threshold_ci,
            "out_of_sample": out_of_sample,
            "break_even_c_fp": float(break_even),
            "by_false_alarm_cost": by_false_alarm_cost,
        }
    )
    report["curve"] = {
        "threshold": [round(float(t), 4) for t in grid],
        "loss": [round(float(v), 2) for v in losses],
        "ci_low": [round(float(v), 2) for v in band[0]],
        "ci_high": [round(float(v), 2) for v in band[1]],
    }

    cut, (low, high) = by_day["cut_vs_default"]
    print(f"Best threshold : {best_t} (expected loss {best_loss:,.0f})")
    print(f"Loss at {DEFAULT_THRESHOLD}    : {by_day['loss_default'][0]:,.0f}")
    print(f"Cut vs default : {cut:.1%} (95% CI {low:.1%} to {high:.1%})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Report saved to {args.out}")


if __name__ == "__main__":
    main()

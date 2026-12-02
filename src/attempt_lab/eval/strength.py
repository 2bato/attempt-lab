"""Backtest longitudinal strength priors with gap and weigh-in context."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.special import ndtr, ndtri

from attempt_lab.config import LIFTS, MEETS_PARQUET, PROCESSED_DIR, TRAIN_END_DATE
from attempt_lab.models.strength import (
    BODYWEIGHT_RATIO_RANGE,
    DAYS_PER_YEAR,
    INITIAL_MEAN_KG,
    INITIAL_SD_KG,
    MIN_OBSERVATIONS,
    MIN_SD_KG,
    add_lift_history,
    add_strength_priors,
    bodyweight_directions,
    lift_outcomes,
)

PRIOR_FILENAME = "strength_priors.parquet"
REPORT_FILENAME = "strength_prior_evaluation.json"
PROBABILITIES = (0.5, 0.8, 0.9)
BODYWEIGHT_CHANGE_THRESHOLD = 0.025
MODEL_COLUMNS = {
    "fixed": ("prior_mean_kg", "fixed_sd_kg"),
    "gap_aware": ("prior_mean_kg", "gap_sd_kg"),
    "bodyweight_aware": ("bodyweight_mean_kg", "gap_sd_kg"),
    "directional_bodyweight": ("directional_mean_kg", "gap_sd_kg"),
}
POLICY_CANDIDATES = ("gap_aware", "bodyweight_aware", "directional_bodyweight")


def score_normal(
    observed: NDArray[np.float64],
    mean: NDArray[np.float64],
    sd: NDArray[np.float64],
) -> dict:
    """Point and distribution metrics for a Gaussian prediction in kilograms."""
    z = (observed - mean) / sd
    cdf = ndtr(z)
    density = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    crps = sd * (z * (2 * cdf - 1) + 2 * density - 1 / np.sqrt(np.pi))
    return {
        "mae_kg": float(np.mean(np.abs(observed - mean))),
        "gaussian_nll": float(np.mean(np.log(sd) + 0.5 * (np.log(2 * np.pi) + z**2))),
        "crps_kg": float(np.mean(crps)),
        "coverage": {
            f"{p:.0%}": float(np.mean(np.abs(z) <= ndtri((1 + p) / 2))) for p in PROBABILITIES
        },
        "mean_sd_kg": float(sd.mean()),
    }


def _score_cohort(priors: pl.DataFrame, model_columns: dict[str, tuple[str, str]]) -> dict:
    observed = priors.filter(pl.col("best_kg").is_not_null())
    models = {}
    if observed.height:
        best = observed["best_kg"].to_numpy()
        models = {
            name: score_normal(best, observed[mean].to_numpy(), observed[sd].to_numpy())
            for name, (mean, sd) in model_columns.items()
        }
    return {
        "lift_rows": priors.height,
        "observed_bests": observed.height,
        "all_missed": priors.filter(pl.col("best_kg").is_null() & pl.col("took_attempt")).height,
        "no_attempt": priors.filter(~pl.col("took_attempt")).height,
        "models": models,
    }


def _score_split(priors: pl.DataFrame, model_columns: dict[str, tuple[str, str]]) -> dict:
    score = partial(_score_cohort, model_columns=model_columns)
    cold_start = pl.col("gap_days").is_null()
    long_gap = pl.col("gap_days") > 365
    ratio = pl.col("bodyweight_ratio")
    usable = ratio.is_between(*BODYWEIGHT_RATIO_RANGE)
    lower = 1 - BODYWEIGHT_CHANGE_THRESHOLD
    upper = 1 + BODYWEIGHT_CHANGE_THRESHOLD
    return {
        "overall": score(priors),
        "by_lift": {lift: score(priors.filter(pl.col("lift") == lift)) for lift in LIFTS},
        "by_history": {
            "no_prior_best": score(priors.filter(cold_start)),
            "return_within_year": score(priors.filter(pl.col("gap_days") <= 365)),
            "return_after_year": score(priors.filter(long_gap)),
        },
        "by_bodyweight_change": {
            "lower": score(priors.filter(usable & (ratio <= lower))),
            "within_threshold": score(
                priors.filter(usable & ratio.is_between(lower, upper, closed="none"))
            ),
            "higher": score(priors.filter(usable & (ratio >= upper))),
            "outside_fit_range": score(priors.filter(~usable)),
            "missing_weigh_in_with_history": score(priors.filter(~cold_start & ratio.is_null())),
        },
        "by_weigh_in_direction": {
            direction: score(priors.filter(condition))
            for direction, condition in bodyweight_directions().items()
        },
        "after_year_by_weigh_in_direction": {
            direction: score(priors.filter(long_gap & condition))
            for direction, condition in bodyweight_directions().items()
        },
    }


def select_bodyweight_policy(validation_scores: dict) -> dict[str, str]:
    """Pick the lowest validation MAE for each direction, preferring the simpler model on ties."""
    policy = {}
    for direction, cohort in validation_scores["by_weigh_in_direction"].items():
        models = cohort["models"]
        errors = {model: models[model]["mae_kg"] for model in POLICY_CANDIDATES if model in models}
        policy[direction] = min(errors, key=errors.__getitem__, default="gap_aware")
    return policy


def apply_bodyweight_policy(priors: pl.DataFrame, policy: dict[str, str]) -> pl.DataFrame:
    """Apply the validation choices to a later split, with baseline fallback."""
    directions = bodyweight_directions()
    mean = (
        pl.when(directions["lighter"])
        .then(pl.col(MODEL_COLUMNS[policy["lighter"]][0]))
        .when(directions["heavier"])
        .then(pl.col(MODEL_COLUMNS[policy["heavier"]][0]))
        .otherwise(pl.col("prior_mean_kg"))
    )
    return priors.with_columns(mean.alias("selected_mean_kg"))


def run_backtest(meets_path: Path, output_dir: Path) -> dict:
    """Write joinable priors and held-out metrics on the canonical meet snapshot."""
    with meets_path.open("rb") as source:
        snapshot_hash = hashlib.file_digest(source, "sha256").hexdigest()
    outcomes = lift_outcomes(pl.scan_parquet(meets_path)).collect()
    priors = add_strength_priors(add_lift_history(outcomes))
    validation = priors.filter(pl.col("split") == "val")
    validation_scores = _score_split(validation, MODEL_COLUMNS)
    policy = select_bodyweight_policy(validation_scores)
    test = priors.filter(pl.col("split") == "test")
    test_scores = _score_split(
        apply_bodyweight_policy(test, policy),
        {**MODEL_COLUMNS, "validation_selected": ("selected_mean_kg", "gap_sd_kg")},
    )
    exponent_columns = [
        "bodyweight_exponent",
        "lighter_bodyweight_exponent",
        "heavier_bodyweight_exponent",
    ]
    exponents = (
        pl.concat([validation, test]).select("lift", *exponent_columns).unique().sort("lift")
    )
    report = {
        "protocol_version": 3,
        "meets_parquet_sha256": snapshot_hash,
        "training_end": TRAIN_END_DATE,
        "min_fit_observations": MIN_OBSERVATIONS,
        "min_sd_kg": MIN_SD_KG,
        "days_per_year": DAYS_PER_YEAR,
        "initial_prior_kg": {"mean": INITIAL_MEAN_KG, "sd": INITIAL_SD_KG},
        "bodyweight": {
            "ratio_range": BODYWEIGHT_RATIO_RANGE,
            "cohort_change_threshold": BODYWEIGHT_CHANGE_THRESHOLD,
            "exponents": dict(exponents.select("lift", "bodyweight_exponent").iter_rows()),
            "directional_exponents": {
                direction: dict(
                    exponents.select("lift", f"{direction}_bodyweight_exponent").iter_rows()
                )
                for direction in bodyweight_directions()
            },
            "selection": {"split": "val", "metric": "mae_kg", "by_direction": policy},
        },
        "splits": {"val": validation_scores, "test": test_scores},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    priors.select(
        "meet_entry_id",
        "lift",
        "last_best_date",
        "gap_days",
        "prior_mean_kg",
        "fixed_sd_kg",
        "gap_sd_kg",
        "bodyweight_ratio",
        "bodyweight_mean_kg",
        "directional_mean_kg",
    ).sort("meet_entry_id", "lift").write_parquet(output_dir / PRIOR_FILENAME, compression="zstd")
    (output_dir / REPORT_FILENAME).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meets", type=Path, default=MEETS_PARQUET)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()
    run_backtest(args.meets, args.output_dir)
    print(f"Wrote {PRIOR_FILENAME} and {REPORT_FILENAME} in {args.output_dir}")


if __name__ == "__main__":
    main()

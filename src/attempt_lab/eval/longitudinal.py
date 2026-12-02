"""Backtest the latest-best and longitudinal models on lifts with prior makes."""

import argparse
from pathlib import Path

import polars as pl

from attempt_lab.config import PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import (
    attach_strength_prior,
    load_attempt_inputs,
    score_by_slot,
    write_attempt_artifacts,
)
from attempt_lab.eval.attempt_context import PRIOR_VARIANT, select_context_model
from attempt_lab.eval.attempt_history import (
    COMPLETED_LIFT_FEATURES,
    SAME_LIFT_FEATURES,
    attach_completed_lifts,
    attach_same_lift_history,
)
from attempt_lab.eval.attempts import eligible_attempts, score_probabilities
from attempt_lab.eval.monotonic import fit_and_evaluate
from attempt_lab.models.longitudinal import (
    HISTORY_FEATURES,
    HISTORY_HALF_LIFE_DAYS,
    attach_longitudinal_history,
)
from attempt_lab.models.monotonic import (
    BOOSTING_ROUNDS,
    FEATURE_CONSTRAINTS,
    PARAMETERS,
    PROBABILITY_FLOOR,
    MonotonicAttemptModel,
)

MODEL_FILENAME = "longitudinal_attempt_models.json"
EVALUATION_FILENAME = "longitudinal_attempt_evaluation.json"
HAS_HISTORY = pl.col("history_best_count") > 0
MEET_DAY_FEATURES = SAME_LIFT_FEATURES + COMPLETED_LIFT_FEATURES


def attach_history_context(attempts: pl.LazyFrame, contexts: pl.DataFrame) -> pl.LazyFrame:
    joined = attach_strength_prior(attempts, contexts, PRIOR_VARIANT)
    return attach_longitudinal_history(attach_completed_lifts(attach_same_lift_history(joined)))


def score_subgroups(attempts: pl.LazyFrame, saved: dict) -> dict:
    model = MonotonicAttemptModel.from_dict(saved)
    by_split = {}
    for split in ("val", "test"):
        rows = eligible_attempts(attempts).filter(pl.col("split") == split).collect()
        probabilities = model.predict(rows)
        made = rows["made"].to_numpy()
        one_best = (rows["history_best_count"] == 1).to_numpy()
        history_groups = {"one_prior_best": one_best, "multiple_prior_bests": ~one_best}
        by_split[split] = {
            "by_slot": score_by_slot(rows, probabilities),
            "by_history": {
                name: score_probabilities(made[mask], probabilities[mask])
                for name, mask in history_groups.items()
                if mask.any()
            },
        }
    return by_split


def run_backtest(processed_dir: Path, output_dir: Path) -> dict:
    import lightgbm as lgb

    attempts, contexts, prior_policy, provenance = load_attempt_inputs(processed_dir)
    print("Building chronological history and the shared attempt cohort ...", flush=True)
    history = attach_history_context(attempts, contexts).collect().lazy()
    counts = (
        eligible_attempts(history)
        .group_by("split")
        .agg(pl.len().alias("all_valid"), HAS_HISTORY.sum().alias("has_prior_make"))
        .sort("split")
        .collect()
    )
    returning = history.filter(HAS_HISTORY)
    candidates = {
        "latest_best": MEET_DAY_FEATURES,
        "longitudinal": MEET_DAY_FEATURES + HISTORY_FEATURES,
    }
    results = {}
    models = {}
    for variant, context_features in candidates.items():
        print(f"Fitting and evaluating {variant} ...", flush=True)
        summary, models[variant] = fit_and_evaluate(returning, context_features=context_features)
        results[variant] = {
            **summary,
            "calibrated_subgroups": score_subgroups(returning, models[variant]),
        }

    selection = {"split": "val", "metric": "raw_log_loss", "model": select_context_model(results)}
    history_policy = {
        "eligibility": "recorded_make_on_earlier_date_in_same_lift",
        "history_half_life_days": HISTORY_HALF_LIFE_DAYS,
        "features": list(HISTORY_FEATURES),
    }
    bundle = {
        "provenance": provenance,
        "prior_policy": prior_policy,
        "prior_variant": PRIOR_VARIANT,
        "history_policy": history_policy,
        "selection": selection,
        "models": models,
    }
    report = {
        "model": "monotonic_lightgbm_longitudinal_comparison",
        "provenance": provenance,
        "prior_policy": prior_policy,
        "prior_variant": PRIOR_VARIANT,
        "history_policy": history_policy,
        "coverage": counts.to_dicts(),
        "lightgbm_version": lgb.__version__,
        "tree_parameters": {
            name: value for name, value in PARAMETERS.items() if name != "monotone_constraints"
        },
        "boosting_rounds": BOOSTING_ROUNDS,
        "calibration": {"fit_split": "val", "method": "isotonic", "floor": PROBABILITY_FLOOR},
        "feature_constraints": {
            name: FEATURE_CONSTRAINTS | dict.fromkeys(features, 0)
            for name, features in candidates.items()
        },
        "selection": selection,
        "models": results,
    }
    write_attempt_artifacts(
        output_dir,
        bundle=bundle,
        model_filename=MODEL_FILENAME,
        report=report,
        report_filename=EVALUATION_FILENAME,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output_dir = args.output_dir or args.processed_dir
    run_backtest(args.processed_dir, output_dir)
    print(f"Wrote {EVALUATION_FILENAME} and {MODEL_FILENAME} in {output_dir}")


if __name__ == "__main__":
    main()

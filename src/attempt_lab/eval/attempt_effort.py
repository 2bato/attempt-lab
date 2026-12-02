"""Compare fixed-capacity boosters with strength-relative earlier-attempt features."""

import argparse
import hashlib
from datetime import date
from pathlib import Path

import polars as pl

from attempt_lab.config import PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import (
    load_attempt_artifact,
    load_attempt_inputs,
    write_attempt_artifacts,
)
from attempt_lab.eval.attempt_context import select_context_model
from attempt_lab.eval.attempt_stage1_v2 import (
    EARLY_STOP_CUTOFF,
    S1V2_CONTEXT,
    S1V2_EXTRA_LOAD,
    attach_s1v2_context,
)
from attempt_lab.eval.attempt_stage1_v2 import EVALUATION_FILENAME as SOURCE_REPORT
from attempt_lab.eval.attempt_v2 import _evaluate_candidate
from attempt_lab.eval.attempts import eligible_attempts, score_probabilities
from attempt_lab.eval.longitudinal import HAS_HISTORY, MEET_DAY_FEATURES
from attempt_lab.eval.strength_v2 import V2_PRIOR_FILENAME
from attempt_lab.models.longitudinal import HISTORY_FEATURES
from attempt_lab.models.monotonic import (
    IsotonicCalibration,
    fit_attempt_model,
    load_monotonic_model,
)

MODEL_FILENAME = "attempt_effort_models.json"
EVALUATION_FILENAME = "attempt_effort_evaluation.json"
REFERENCE = "v2_s1_v2_tuned"
CHALLENGER = "strength_relative_attempts"
CALIBRATION_CHECK_START = date(2024, 7, 1)
STATE_FEATURES = (
    "prev_weight_over_prior",
    "prev_load_z",
    "opener_weight_over_prior",
    "opener_load_z",
)
LOAD_FEATURES = ("jump_over_prior_sd",)


def _small_jump_check(rows: pl.DataFrame, model) -> dict:
    """Fit an early-2024 pooled map and check the target group in late 2024."""
    early = rows.filter(pl.col("Date") < CALIBRATION_CHECK_START)
    late = rows.filter(
        pl.col("Date") >= CALIBRATION_CHECK_START,
        pl.col("lift") == "deadlift",
        pl.col("attempt_num") == 3,
        pl.col("jump_pct").is_between(0, 0.025, closed="right"),
    )
    if late.is_empty():
        raise ValueError("Late 2024 contains no third deadlifts with small positive jumps")
    calibration = IsotonicCalibration.fit(model.predict_raw(early), early["made"].to_numpy())
    predictions = calibration.predict(model.predict_raw(late))
    made = late["made"].to_numpy()
    return {
        **score_probabilities(made, predictions),
        "mean_prediction": float(predictions.mean()),
        "signed_bias": float((predictions - made).mean()),
    }


def run_backtest(processed_dir: Path, output_dir: Path) -> dict:
    import lightgbm as lgb

    attempts, _, prior_policy, provenance = load_attempt_inputs(processed_dir)
    with (processed_dir / V2_PRIOR_FILENAME).open("rb") as prior_file:
        provenance["strength_priors_v2_parquet_sha256"] = hashlib.file_digest(
            prior_file, "sha256"
        ).hexdigest()
    source_report, bundle = load_attempt_artifact(
        processed_dir,
        SOURCE_REPORT,
        provenance=provenance,
        prior_policy=prior_policy,
        build_target="attempt-s1v2",
    )
    if source_report["lightgbm_version"] != lgb.__version__:
        raise ValueError("Reference LightGBM version differs. Rebuild with make attempt-s1v2.")
    reference = load_monotonic_model(bundle["models"][REFERENCE])
    params = reference.booster.params
    settings = {
        "boosting_rounds": reference.booster.num_trees(),
        "num_leaves": int(params["num_leaves"]),
        "learning_rate": float(params["learning_rate"]),
        "colsample_bytree": float(params["feature_fraction"]),
        "reg_lambda": float(params["lambda_l2"]),
    }

    print("Building the same history-eligible Stage 1 v2 cohort ...", flush=True)
    returning = attach_s1v2_context(attempts, processed_dir=processed_dir).filter(HAS_HISTORY)
    returning = returning.collect().lazy()
    eligible = eligible_attempts(returning)
    train = eligible.filter(pl.col("split") == "train").collect()
    # Match the order of the tuned reference's final training set.
    train = pl.concat(
        [
            train.filter(pl.col("Date") < EARLY_STOP_CUTOFF),
            train.filter(pl.col("Date") >= EARLY_STOP_CUTOFF),
        ]
    )
    frames = {
        split: eligible.filter(pl.col("split") == split).collect() for split in ("val", "test")
    }
    val = frames["val"]
    print(f"Fitting the challenger at {settings['boosting_rounds']} trees ...", flush=True)
    challenger = fit_attempt_model(
        train,
        val,
        context_features=MEET_DAY_FEATURES + HISTORY_FEATURES + S1V2_CONTEXT + STATE_FEATURES,
        extra_load_features=S1V2_EXTRA_LOAD + LOAD_FEATURES,
        federation_vocab=reference.federation_vocab,
        fit_slot_cal=True,
        **settings,
    )
    train_attempts = train.height
    del train
    print("Scoring both periods and checking fixed-state weight sweeps ...", flush=True)
    evaluated, saved = _evaluate_candidate(
        returning, frames, challenger, train_attempts=train_attempts, val_attempts=val.height
    )
    models = {REFERENCE: bundle["models"][REFERENCE], CHALLENGER: saved}
    results = {
        REFERENCE: source_report["models"][REFERENCE],
        CHALLENGER: evaluated,
    }
    for name, model in ((REFERENCE, reference), (CHALLENGER, challenger)):
        results[name] = {**results[name], "late_2024_small_jumps": _small_jump_check(val, model)}
    metadata = {
        "provenance": provenance,
        "prior_policy": prior_policy,
        "source_artifact": source_report["model_artifact"],
        "selection": {
            "split": "val",
            "metric": "raw_log_loss",
            "model": select_context_model(results),
        },
        "settings": settings,
        "new_state_features": list(STATE_FEATURES),
        "new_load_features": list(LOAD_FEATURES),
        "small_jump_check_start": CALIBRATION_CHECK_START.isoformat(),
    }
    report = {
        **metadata,
        "model": "monotonic_lightgbm_strength_relative_attempts",
        "lightgbm_version": lgb.__version__,
        "coverage": source_report["coverage"],
        "models": results,
    }
    write_attempt_artifacts(
        output_dir,
        bundle={**metadata, "models": models},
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

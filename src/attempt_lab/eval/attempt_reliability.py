"""Test whether difficulty-adjusted historical make rates add predictive signal."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import polars as pl

from attempt_lab.config import PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import (
    ATTEMPT_KEYS,
    load_attempt_artifact,
    load_attempt_inputs,
    write_attempt_artifacts,
)
from attempt_lab.eval.attempt_context import select_context_model
from attempt_lab.eval.attempt_effort import CALIBRATION_CHECK_START
from attempt_lab.eval.attempt_effort import CHALLENGER as REFERENCE
from attempt_lab.eval.attempt_effort import EVALUATION_FILENAME as SOURCE_REPORT
from attempt_lab.eval.attempt_stage1_v2 import EARLY_STOP_CUTOFF, attach_s1v2_context
from attempt_lab.eval.attempt_v2 import _evaluate_candidate
from attempt_lab.eval.attempts import eligible_attempts, score_probabilities
from attempt_lab.eval.longitudinal import HAS_HISTORY
from attempt_lab.eval.strength import PRIOR_FILENAME
from attempt_lab.eval.strength_v2 import V2_PRIOR_FILENAME
from attempt_lab.models.longitudinal import HISTORY_HALF_LIFE_DAYS
from attempt_lab.models.monotonic import (
    ALL_MONOTONE_CONSTRAINTS,
    DYNAMIC_LOAD_CONSTRAINTS,
    IsotonicCalibration,
    MonotonicAttemptModel,
    fit_attempt_model,
)
from attempt_lab.models.reliability import (
    DIFFICULTY_PSEUDO_ATTEMPTS,
    DIFFICULTY_TRAIN_END,
    LOAD_RATIO_BREAKS,
    RELIABILITY_FEATURES,
    RELIABILITY_PSEUDO_ATTEMPTS,
    attach_reliability,
    historical_attempt_residuals,
)

MODEL_FILENAME = "attempt_reliability_models.json"
EVALUATION_FILENAME = "attempt_reliability_evaluation.json"
CHALLENGER = "difficulty_adjusted_reliability"
SMALL_DL3_JUMP = (
    (pl.col("lift") == "deadlift")
    & (pl.col("attempt_num") == 3)
    & pl.col("jump_pct").is_between(0, 0.025, closed="right")
)


def _summarize_small_jumps(rows: pl.DataFrame, probabilities: np.ndarray) -> dict:
    made = rows["made"].to_numpy()
    previous = rows["prev_made"].to_numpy()
    cohorts = {
        "all": np.ones(rows.height, dtype=bool),
        "after_make": previous == 1,
        "after_miss": previous == 0,
    }
    return {
        name: {
            **score_probabilities(made[mask], probabilities[mask]),
            "signed_bias": float((probabilities[mask] - made[mask]).mean()),
        }
        for name, mask in cohorts.items()
        if mask.any()
    }


def _small_jump_checks(frames: dict[str, pl.DataFrame], model: MonotonicAttemptModel) -> dict:
    val = frames["val"]
    early = val.filter(pl.col("Date") < CALIBRATION_CHECK_START)
    late = val.filter(pl.col("Date") >= CALIBRATION_CHECK_START, SMALL_DL3_JUMP)
    test = frames["test"].filter(SMALL_DL3_JUMP)
    calibration = IsotonicCalibration.fit(model.predict_raw(early), early["made"].to_numpy())
    raw_test = model.predict_raw(test)
    return {
        "late_2024": _summarize_small_jumps(late, calibration.predict(model.predict_raw(late))),
        "test_pooled": _summarize_small_jumps(test, model.calibration.predict(raw_test)),
        "test_by_slot": _summarize_small_jumps(test, model.calibrate(test, raw_test)),
    }


def run_backtest(processed_dir: Path, output_dir: Path) -> dict:
    import lightgbm as lgb

    attempts, _, prior_policy, provenance = load_attempt_inputs(processed_dir)
    with (processed_dir / V2_PRIOR_FILENAME).open("rb") as prior_file:
        provenance["strength_priors_v2_parquet_sha256"] = hashlib.file_digest(
            prior_file, "sha256"
        ).hexdigest()
    source_report, source_bundle = load_attempt_artifact(
        processed_dir,
        SOURCE_REPORT,
        provenance=provenance,
        prior_policy=prior_policy,
        build_target="attempt-effort",
    )
    if source_report["lightgbm_version"] != lgb.__version__:
        raise ValueError("Reference LightGBM version differs. Rebuild with make attempt-effort.")
    reference = MonotonicAttemptModel.from_dict(source_bundle["models"][REFERENCE])
    settings = source_report["settings"]
    feature_names = reference.booster.feature_name()
    context = tuple(name for name in feature_names if name not in ALL_MONOTONE_CONSTRAINTS)
    load_features = tuple(name for name in feature_names if name in DYNAMIC_LOAD_CONSTRAINTS)
    print("Building chronological expected make rates and lifter residuals ...", flush=True)
    # With an earlier make, the v1 prior mean is the recorded last best.
    prior = (
        pl.scan_parquet(processed_dir / PRIOR_FILENAME)
        .filter(pl.col("gap_days") > 0)
        .select(*ATTEMPT_KEYS, pl.col("prior_mean_kg").alias("last_best_kg"))
    )
    observed = eligible_attempts(attempts).join(prior, on=ATTEMPT_KEYS, how="inner", validate="m:1")
    residuals = historical_attempt_residuals(observed).collect()
    returning = attach_s1v2_context(attempts, processed_dir=processed_dir).filter(HAS_HISTORY)
    returning = attach_reliability(returning, residuals.lazy()).collect().lazy()
    residual_count = residuals.height
    del residuals
    eligible = eligible_attempts(returning)
    train = eligible.filter(pl.col("split") == "train").collect()
    train = pl.concat(
        [
            train.filter(pl.col("Date") < EARLY_STOP_CUTOFF),
            train.filter(pl.col("Date") >= EARLY_STOP_CUTOFF),
        ]
    )
    frames = {
        split: eligible.filter(pl.col("split") == split).collect() for split in ("val", "test")
    }
    coverage = (
        eligible.group_by("split")
        .agg(
            pl.len().alias("attempts"),
            pl.any_horizontal(pl.col(RELIABILITY_FEATURES) != 0).sum().alias("nonzero_reliability"),
        )
        .sort("split")
        .collect()
        .to_dicts()
    )
    val = frames["val"]
    source_metrics = source_report["models"][REFERENCE]
    expected_attempts = source_metrics["raw"]["splits"]["test"]["observed"]["attempts"]
    if (
        train.height != source_metrics["training_attempts"]
        or val.height != source_metrics["calibration_attempts"]
        or frames["test"].height != expected_attempts
    ):
        raise ValueError("Reference and challenger attempt counts differ")
    print(f"Fitting the challenger at {settings['boosting_rounds']} trees ...", flush=True)
    challenger = fit_attempt_model(
        train,
        val,
        context_features=context + RELIABILITY_FEATURES,
        extra_load_features=load_features,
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
    results = {REFERENCE: source_metrics, CHALLENGER: evaluated}
    for name, model in ((REFERENCE, reference), (CHALLENGER, challenger)):
        results[name] = {
            **results[name],
            "small_jump_by_previous_result": _small_jump_checks(frames, model),
        }
    metadata = {
        "provenance": provenance,
        "prior_policy": prior_policy,
        "source_artifact": source_report["model_artifact"],
        "settings": settings,
        "difficulty_training_end": DIFFICULTY_TRAIN_END.isoformat(),
        "difficulty_load_ratio_breaks": LOAD_RATIO_BREAKS,
        "difficulty_pseudo_attempts": DIFFICULTY_PSEUDO_ATTEMPTS,
        "reliability_pseudo_attempts": RELIABILITY_PSEUDO_ATTEMPTS,
        "reliability_half_life_days": HISTORY_HALF_LIFE_DAYS,
        "reliability_features": RELIABILITY_FEATURES,
        "small_jump_check_start": CALIBRATION_CHECK_START.isoformat(),
        "selection": {
            "split": "val",
            "metric": "raw_log_loss",
            "model": select_context_model(results),
        },
    }
    report = {
        **metadata,
        "model": "monotonic_lightgbm_difficulty_adjusted_reliability",
        "lightgbm_version": lgb.__version__,
        "coverage": coverage,
        "historical_attempts_scored": residual_count,
        "models": results,
    }
    write_attempt_artifacts(
        output_dir,
        bundle={
            **metadata,
            "models": {REFERENCE: source_bundle["models"][REFERENCE], CHALLENGER: saved},
        },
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

"""Compare a smooth conditional load curve with the selected LightGBM model."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

from attempt_lab.config import LIFTS, PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import (
    assert_monotonic,
    load_attempt_artifact,
    load_attempt_inputs,
    write_attempt_artifacts,
)
from attempt_lab.eval.attempt_context import select_context_model
from attempt_lab.eval.attempt_effort import CALIBRATION_CHECK_START
from attempt_lab.eval.attempt_effort import CHALLENGER as REFERENCE
from attempt_lab.eval.attempt_effort import EVALUATION_FILENAME as SOURCE_REPORT
from attempt_lab.eval.attempt_reliability import (
    SMALL_DL3_JUMP,
    _small_jump_checks,
    _summarize_small_jumps,
)
from attempt_lab.eval.attempt_stage1_v2 import attach_s1v2_context
from attempt_lab.eval.attempt_v2 import _load_response_diagnostics, _score_subgroups
from attempt_lab.eval.attempts import eligible_attempts, evaluate_attempts
from attempt_lab.eval.longitudinal import HAS_HISTORY
from attempt_lab.eval.strength_v2 import V2_PRIOR_FILENAME
from attempt_lab.models.monotonic import (
    ALL_MONOTONE_CONSTRAINTS,
    DYNAMIC_LOAD_CONSTRAINTS,
    MonotonicAttemptModel,
    fit_attempt_model,
)
from attempt_lab.models.smooth_response import (
    CURVE_RIDGE,
    LOAD_FEATURES,
    NUM_SLOTS,
    STATE_LEAVES,
    STATE_TREES,
    SmoothAttemptModel,
    fit_smooth_attempt_model,
    fit_smooth_calibration,
)

MODEL_FILENAME = "smooth_response_models.json"
EVALUATION_FILENAME = "smooth_response_evaluation.json"
CHALLENGER = "smooth_load_response"
COMPACT_CONTROL = "compact_lightgbm"


def _smooth_small_jump_checks(frames: dict[str, pl.DataFrame], model: SmoothAttemptModel) -> dict:
    val = frames["val"]
    early = val.filter(pl.col("Date") < CALIBRATION_CHECK_START)
    late = val.filter(pl.col("Date") >= CALIBRATION_CHECK_START, SMALL_DL3_JUMP)
    test = frames["test"].filter(SMALL_DL3_JUMP)
    intercept, slope = fit_smooth_calibration(model.predict_logit(early), early["made"].to_numpy())
    return {
        "late_2024": _summarize_small_jumps(
            late, expit(intercept + slope * model.predict_logit(late))
        ),
        "test_pooled": _summarize_small_jumps(test, model.predict(test)),
    }


def _curve_parameters(model: SmoothAttemptModel) -> list[dict]:
    return [
        {
            "lift": lift,
            "attempt_num": slot + 1,
            "previous_result": previous,
            "intercept": float(intercept),
            "slope_per_prior_sd": float(slope),
        }
        for (lift, slot, previous), (intercept, slope) in zip(
            (
                (lift, slot, previous)
                for lift in LIFTS
                for slot in range(NUM_SLOTS)
                for previous in ("unknown", "miss", "make")
            ),
            model.group_curves,
            strict=True,
        )
        if slot or previous == "unknown"
    ]


def _evaluate_candidate(
    returning: pl.LazyFrame,
    frames: dict[str, pl.DataFrame],
    model: SmoothAttemptModel | MonotonicAttemptModel,
    train_attempts: int,
) -> tuple[dict, dict]:
    saved = model.to_dict()
    check = frames["val"].head(512)
    if not np.array_equal(type(model).from_dict(saved).predict(check), model.predict(check)):
        raise ValueError("Reloaded model produces different predictions")
    raw = evaluate_attempts(returning, model.predict_raw)
    calibrated = evaluate_attempts(returning, model.predict)
    assert_monotonic({"raw": raw, "calibrated": calibrated})
    return {
        "training_attempts": train_attempts,
        "calibration_attempts": frames["val"].height,
        "serialized_pooled_bytes": len(json.dumps(saved).encode("utf-8")),
        "raw": raw,
        "calibrated": calibrated,
        "calibrated_subgroups": _score_subgroups(frames, model),
        "load_response": _load_response_diagnostics(frames, model),
    }, saved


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
    feature_names = reference.booster.feature_name()
    state_features = [name for name in feature_names if name not in LOAD_FEATURES]

    print("Building the shared history-eligible cohort ...", flush=True)
    returning = (
        attach_s1v2_context(attempts, processed_dir=processed_dir)
        .filter(HAS_HISTORY)
        .collect()
        .lazy()
    )
    eligible = eligible_attempts(returning)
    train = eligible.filter(pl.col("split") == "train").collect()
    frames = {
        split: eligible.filter(pl.col("split") == split).collect() for split in ("val", "test")
    }
    reference_metrics = source_report["models"][REFERENCE]
    if train.height != reference_metrics["training_attempts"] or any(
        frame.height != reference_metrics["raw"]["splits"][split]["observed"]["attempts"]
        for split, frame in frames.items()
    ):
        raise ValueError("Reference and challenger attempt counts differ")

    print("Fitting smooth group curves and their state corrections ...", flush=True)
    model = fit_smooth_attempt_model(
        train,
        frames["val"],
        state_features=state_features,
        federation_vocab=reference.federation_vocab,
    )
    print("Fitting the compact LightGBM control with the same tree budget ...", flush=True)
    state_params = model.state_booster.params
    settings = {
        "boosting_rounds": STATE_TREES,
        "num_leaves": STATE_LEAVES,
        "learning_rate": float(state_params["learning_rate"]),
        "colsample_bytree": float(state_params["feature_fraction"]),
        "reg_lambda": float(state_params["lambda_l2"]),
    }
    compact = fit_attempt_model(
        train,
        frames["val"],
        context_features=tuple(
            name for name in feature_names if name not in ALL_MONOTONE_CONSTRAINTS
        ),
        extra_load_features=tuple(
            name for name in feature_names if name in DYNAMIC_LOAD_CONSTRAINTS
        ),
        federation_vocab=reference.federation_vocab,
        **settings,
    )
    train_attempts = train.height
    del train

    print("Scoring observed attempts and fixed-state load sweeps ...", flush=True)
    smooth_metrics, saved = _evaluate_candidate(returning, frames, model, train_attempts)
    compact_metrics, compact_saved = _evaluate_candidate(returning, frames, compact, train_attempts)
    results = {
        REFERENCE: {
            **reference_metrics,
            "small_jump_by_previous_result": _small_jump_checks(frames, reference),
        },
        COMPACT_CONTROL: {
            **compact_metrics,
            "small_jump_by_previous_result": _small_jump_checks(frames, compact),
        },
        CHALLENGER: {
            **smooth_metrics,
            "small_jump_by_previous_result": _smooth_small_jump_checks(frames, model),
            "group_curves": _curve_parameters(model),
        },
    }
    metadata = {
        "provenance": provenance,
        "prior_policy": prior_policy,
        "source_artifact": source_report["model_artifact"],
        "settings": {
            "compact_booster": settings,
            "curve_ridge": CURVE_RIDGE,
            "state_features": state_features,
            "calibration": "positive_affine_logit",
        },
        "small_jump_check_start": CALIBRATION_CHECK_START.isoformat(),
        "selection": {
            "split": "val",
            "metric": "raw_log_loss",
            "model": select_context_model(results),
        },
    }
    report = {
        **metadata,
        "model": "smooth_logistic_load_response_comparison",
        "lightgbm_version": lgb.__version__,
        "coverage": source_report["coverage"],
        "models": results,
    }
    write_attempt_artifacts(
        output_dir,
        bundle={
            **metadata,
            "models": {
                REFERENCE: source_bundle["models"][REFERENCE],
                COMPACT_CONTROL: compact_saved,
                CHALLENGER: saved,
            },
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

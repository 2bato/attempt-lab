"""Select a calibration method chronologically with the attempt booster held fixed."""

import argparse
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from attempt_lab.config import PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import (
    assert_monotonic,
    attach_strength_prior,
    load_attempt_artifact,
    load_attempt_inputs,
    score_by_slot,
    write_attempt_artifacts,
)
from attempt_lab.eval.attempt_context import EVALUATION_FILENAME as CONTEXT_REPORT
from attempt_lab.eval.attempt_history import attach_completed_lifts, attach_same_lift_history
from attempt_lab.eval.attempts import eligible_attempts, evaluate_attempts, score_probabilities
from attempt_lab.models.monotonic import (
    PROBABILITY_FLOOR,
    IsotonicCalibration,
    MonotonicAttemptModel,
    fit_slot_calibrations,
)

SOURCE_VARIANT = "completed_lifts"
SELECTION_START = date(2024, 7, 1)
MODEL_FILENAME = "attempt_calibrated_model.json"
EVALUATION_FILENAME = "attempt_calibration_evaluation.json"


def _score_raw(eligible: pl.LazyFrame, model: MonotonicAttemptModel, split: str) -> pl.DataFrame:
    frame = eligible.filter(pl.col("split") == split).collect()
    return frame.select("Date", "lift", "attempt_num", "made").with_columns(
        pl.Series("raw_probability", model.predict_raw(frame))
    )


def _fit_calibration_candidates(
    model: MonotonicAttemptModel, scores: pl.DataFrame
) -> dict[str, MonotonicAttemptModel]:
    if scores["made"].n_unique() != 2:
        raise ValueError("Calibration requires both made and missed attempts")
    pooled = IsotonicCalibration.fit(
        scores["raw_probability"].to_numpy(), scores["made"].to_numpy()
    )
    return {
        "pooled": replace(model, calibration=pooled, slot_calibration={}),
        "by_slot": replace(
            model, calibration=pooled, slot_calibration=fit_slot_calibrations(scores)
        ),
    }


def _score_observed(scores: pl.DataFrame, model: MonotonicAttemptModel) -> dict:
    probabilities = model.calibrate(scores, scores["raw_probability"].to_numpy())
    return {
        "overall": score_probabilities(scores["made"].to_numpy(), probabilities),
        "by_slot": score_by_slot(scores, probabilities),
    }


def select_calibration(results: dict) -> str:
    """Choose by late-2024 log loss and prefer the pooled map on ties."""
    return min(results, key=lambda name: (results[name]["overall"]["log_loss"], name != "pooled"))


def _sample_summary(scores: pl.DataFrame) -> dict:
    return {
        "date_range": [scores["Date"].min().isoformat(), scores["Date"].max().isoformat()],
        "attempts": scores.height,
    }


def run_backtest(processed_dir: Path, output_dir: Path) -> dict:
    attempts, contexts, prior_policy, provenance = load_attempt_inputs(processed_dir)
    source_report, source_bundle = load_attempt_artifact(
        processed_dir,
        CONTEXT_REPORT,
        provenance=provenance,
        prior_policy=prior_policy,
        build_target="attempt-context",
    )
    model = MonotonicAttemptModel.from_dict(source_bundle["models"][SOURCE_VARIANT])
    prior_variant = source_bundle["prior_variant"]
    joined = attach_strength_prior(attempts, contexts, prior_variant)
    joined = attach_completed_lifts(attach_same_lift_history(joined))
    eligible = eligible_attempts(joined)
    print("Fitting on January–June and comparing on July–December 2024 ...", flush=True)
    validation = _score_raw(eligible, model, "val")
    early = validation.filter(pl.col("Date") < SELECTION_START)
    late = validation.filter(pl.col("Date") >= SELECTION_START)
    if late.is_empty():
        raise ValueError("Calibration selection requires attempts from July–December 2024")
    early_models = _fit_calibration_candidates(model, early)
    selection_scores = {name: _score_observed(late, item) for name, item in early_models.items()}
    method = select_calibration(selection_scores)

    print(
        f"Selected {method}. Refitting on all 2024 attempts and scoring the test split ...",
        flush=True,
    )
    models = _fit_calibration_candidates(model, validation)
    test = _score_raw(eligible, model, "test")
    test_raw = test["raw_probability"].to_numpy()
    evaluations = {name: evaluate_attempts(joined, item.predict) for name, item in models.items()}
    assert_monotonic(evaluations)
    saved = models[method].to_dict()
    reloaded = MonotonicAttemptModel.from_dict(saved)
    probe = test.head(512)
    raw = probe["raw_probability"].to_numpy()
    if not np.array_equal(reloaded.calibrate(probe, raw), models[method].calibrate(probe, raw)):
        raise ValueError("Reloaded calibration produces different predictions")

    selection = {"metric": "log_loss", "method": method, "starts_on": SELECTION_START.isoformat()}
    bundle = {
        "provenance": provenance,
        "prior_policy": prior_policy,
        "prior_variant": prior_variant,
        "source_artifact": source_report["model_artifact"],
        "source_variant": SOURCE_VARIANT,
        "selection": selection,
        "model": saved,
    }
    report = {
        "model": "monotonic_lightgbm_calibration_comparison",
        "provenance": provenance,
        "prior_policy": prior_policy,
        "prior_variant": prior_variant,
        "source_artifact": source_report["model_artifact"],
        "source_variant": SOURCE_VARIANT,
        "calibration_floor": PROBABILITY_FLOOR,
        "early_fit": _sample_summary(early),
        "selection": {**selection, **_sample_summary(late), "models": selection_scores},
        "full_fit": _sample_summary(validation),
        "models": {
            name: {
                "slot_maps": len(item.slot_calibration),
                "evaluation": evaluations[name],
                "test_by_slot": score_by_slot(test, item.calibrate(test, test_raw)),
            }
            for name, item in models.items()
        },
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

"""Compare shared readiness, monotone splines, and historical weight choice."""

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
from attempt_lab.eval.attempt_effort import CHALLENGER as REFERENCE
from attempt_lab.eval.attempt_effort import EVALUATION_FILENAME as EFFORT_REPORT
from attempt_lab.eval.attempt_reliability import _small_jump_checks
from attempt_lab.eval.attempt_stage1_v2 import attach_s1v2_context
from attempt_lab.eval.attempts import eligible_attempts, load_candidates
from attempt_lab.eval.longitudinal import HAS_HISTORY
from attempt_lab.eval.smooth_response import CHALLENGER as LINEAR_CURVE
from attempt_lab.eval.smooth_response import (
    COMPACT_CONTROL,
    _evaluate_candidate,
    _smooth_small_jump_checks,
)
from attempt_lab.eval.smooth_response import EVALUATION_FILENAME as SMOOTH_REPORT
from attempt_lab.eval.strength import PRIOR_FILENAME
from attempt_lab.eval.strength_v2 import V2_PRIOR_FILENAME
from attempt_lab.models.monotonic import (
    ALL_MONOTONE_CONSTRAINTS,
    DYNAMIC_LOAD_CONSTRAINTS,
    MonotonicAttemptModel,
    fit_attempt_model,
)
from attempt_lab.models.readiness import (
    ATTEMPT_ID,
    QUADRATURE_ORDER,
    READINESS_FEATURES,
    READINESS_SD,
    meet_readiness_features,
)
from attempt_lab.models.reliability import historical_attempt_residuals
from attempt_lab.models.smooth_response import (
    LOAD_FEATURES,
    SPLINE_KNOTS,
    SPLINE_WIDTH,
    SmoothAttemptModel,
    fit_smooth_attempt_model,
)
from attempt_lab.models.weight_choice import (
    CHOICE_LEAVES,
    CHOICE_TREES,
    JUMP_BREAKS,
    JUMP_LABELS,
    WeightChoiceModel,
    choice_frequency_table,
    fit_weight_choice,
    jump_classes,
    predict_choice_frequency,
)

MODEL_FILENAME = "model_alternatives_models.json"
EVALUATION_FILENAME = "model_alternatives_evaluation.json"
READINESS = "shared_meet_readiness"
SPLINE = "monotone_spline"
LOW_CHOICE_PROBABILITY = 0.05


def _choice_rows(frame: pl.DataFrame) -> pl.DataFrame:
    previous = pl.col("prev_weight_kg")
    return frame.filter(
        pl.col("attempt_num") > 1,
        previous.is_finite(),
        previous > 0,
        pl.col("prev_made").is_in([0, 1]),
    )


def _choice_metrics(rows: pl.DataFrame, probabilities: np.ndarray) -> dict:
    actual = jump_classes(rows)
    chosen = probabilities[np.arange(rows.height), actual]
    class_mask = probabilities <= LOW_CHOICE_PROBABILITY
    # A repeat after a make is unavailable, rather than a rare legal choice.
    class_mask[rows["prev_made"].to_numpy() == 1, 0] = False
    low_choice_rows = class_mask[np.arange(rows.height), actual]
    low_bands = int(class_mask.sum())
    return {
        "attempts": rows.height,
        "choice_log_loss": float(-np.log(np.clip(chosen, 1e-15, 1)).mean()),
        "top1_accuracy": float((probabilities.argmax(axis=1) == actual).mean()),
        "chosen_in_low_support_band": float(low_choice_rows.mean()),
        "low_support_bands": low_bands,
        "predicted_selection_rate_in_low_support_bands": (
            float(probabilities[class_mask].mean()) if low_bands else None
        ),
        "observed_selection_rate_in_low_support_bands": float(low_choice_rows.sum() / low_bands)
        if low_bands
        else None,
    }


def _choice_audit(
    frames: dict[str, pl.DataFrame],
    choice: WeightChoiceModel,
    frequency: np.ndarray,
    reference: MonotonicAttemptModel,
    spline: SmoothAttemptModel,
) -> dict:
    scores = {}
    for split, frame in frames.items():
        rows = _choice_rows(frame)
        probabilities = choice.predict(rows)
        baseline = predict_choice_frequency(rows, frequency)
        dl3 = ((rows["lift"] == "deadlift") & (rows["attempt_num"] == 3)).to_numpy()
        scores[split] = {
            "frequency_control": _choice_metrics(rows, baseline),
            "context_model": _choice_metrics(rows, probabilities),
            "third_deadlift": {
                "frequency_control": _choice_metrics(rows.filter(dl3), baseline[dl3]),
                "context_model": _choice_metrics(rows.filter(dl3), probabilities[dl3]),
            },
        }
    rows = _choice_rows(frames["test"])
    grid = load_candidates(rows)
    # Fit the choice distribution once per state; candidates only select its band.
    state_probabilities = choice.predict(grid.unique("sweep_id", keep="first", maintain_order=True))
    state_ids = grid["sweep_id"].to_numpy()
    _, state_rows = np.unique(state_ids, return_inverse=True)
    support = state_probabilities[state_rows, jump_classes(grid)]
    reference_prob = reference.with_slot_calibration({}).predict(grid)
    spline_prob = spline.predict(grid)
    scored = grid.select("sweep_id", "lift", "attempt_num").with_columns(
        pl.Series("support", support),
        pl.Series("reference", reference_prob),
        pl.Series("spline", spline_prob),
    )
    return {
        "splits": scores,
        "test_plus_5kg_pairs": (
            scored.with_columns(
                (pl.col("reference") - pl.col("reference").shift(-2).over("sweep_id")).alias(
                    "reference_drop"
                ),
                (pl.col("spline") - pl.col("spline").shift(-2).over("sweep_id")).alias(
                    "spline_drop"
                ),
                (
                    pl.min_horizontal("support", pl.col("support").shift(-2).over("sweep_id"))
                    <= LOW_CHOICE_PROBABILITY
                ).alias("low_support"),
            )
            .filter(pl.col("reference_drop").is_not_null())
            .group_by("lift", "attempt_num", "low_support")
            .agg(
                pl.len().alias("pairs"),
                pl.col("reference_drop").mean(),
                pl.col("spline_drop").mean(),
                (pl.col("reference_drop") - pl.col("spline_drop"))
                .abs()
                .mean()
                .alias("mean_abs_gap"),
            )
            .sort("lift", "attempt_num", "low_support")
            .to_dicts()
        ),
    }


def attach_readiness_context(attempts: pl.LazyFrame, *, processed_dir: Path) -> pl.LazyFrame:
    """Reconstruct the readiness model's history-eligible attempt states."""
    prior = (
        pl.scan_parquet(processed_dir / PRIOR_FILENAME)
        .filter(pl.col("gap_days") > 0)
        .select(*ATTEMPT_KEYS, pl.col("prior_mean_kg").alias("last_best_kg"))
    )
    observed = eligible_attempts(attempts).join(prior, on=ATTEMPT_KEYS, how="inner", validate="m:1")
    expected = historical_attempt_residuals(observed, include_meet_entry_id=True)
    readiness = meet_readiness_features(attempts, expected).collect().lazy()
    return (
        attach_s1v2_context(attempts, processed_dir=processed_dir)
        .filter(HAS_HISTORY)
        .join(readiness, on=ATTEMPT_ID, how="left", validate="1:1", maintain_order="left")
    )


def run_backtest(processed_dir: Path, output_dir: Path) -> dict:
    import lightgbm as lgb

    attempts, _, policy, provenance = load_attempt_inputs(processed_dir)
    with (processed_dir / V2_PRIOR_FILENAME).open("rb") as prior_file:
        provenance["strength_priors_v2_parquet_sha256"] = hashlib.file_digest(
            prior_file, "sha256"
        ).hexdigest()
    effort_report, effort_bundle = load_attempt_artifact(
        processed_dir,
        EFFORT_REPORT,
        provenance=provenance,
        prior_policy=policy,
        build_target="attempt-effort",
    )
    smooth_report, _ = load_attempt_artifact(
        processed_dir,
        SMOOTH_REPORT,
        provenance=provenance,
        prior_policy=policy,
        build_target="smooth-response",
    )
    if (
        effort_report["lightgbm_version"] != lgb.__version__
        or smooth_report["lightgbm_version"] != lgb.__version__
        or smooth_report["source_artifact"] != effort_report["model_artifact"]
    ):
        raise ValueError("The saved comparators use different inputs or LightGBM versions")
    reference = MonotonicAttemptModel.from_dict(effort_bundle["models"][REFERENCE])
    names = reference.booster.feature_name()
    state_features = [name for name in names if name not in LOAD_FEATURES]
    print("Building chronological difficulty baselines and meet readiness ...", flush=True)
    returning = attach_readiness_context(attempts, processed_dir=processed_dir).collect().lazy()
    eligible = eligible_attempts(returning)
    train = eligible.filter(pl.col("split") == "train").collect()
    frames = {
        split: eligible.filter(pl.col("split") == split).collect() for split in ("val", "test")
    }
    reference_metrics = effort_report["models"][REFERENCE]
    if train.height != reference_metrics["training_attempts"] or any(
        frame.height != reference_metrics["raw"]["splits"][split]["observed"]["attempts"]
        for split, frame in frames.items()
    ):
        raise ValueError("History-eligible cohort differs from the reference")
    print("Fitting the readiness challenger ...", flush=True)
    ready = fit_attempt_model(
        train,
        frames["val"],
        context_features=tuple(name for name in names if name not in ALL_MONOTONE_CONSTRAINTS)
        + READINESS_FEATURES,
        extra_load_features=tuple(name for name in names if name in DYNAMIC_LOAD_CONSTRAINTS),
        federation_vocab=reference.federation_vocab,
        **effort_report["settings"],
    )
    print("Fitting the monotone spline challenger ...", flush=True)
    spline = fit_smooth_attempt_model(
        train,
        frames["val"],
        state_features=state_features,
        federation_vocab=reference.federation_vocab,
        knots=SPLINE_KNOTS,
    )
    print("Fitting the historical weight-choice model ...", flush=True)
    choice_train = _choice_rows(train)
    choice = fit_weight_choice(
        choice_train, state_features=state_features, federation_vocab=reference.federation_vocab
    )
    frequencies = choice_frequency_table(choice_train)
    train_count = train.height
    del train, choice_train
    chosen_model = choice.to_dict()
    probe = _choice_rows(frames["val"]).head(512)
    if not np.array_equal(
        WeightChoiceModel.from_dict(chosen_model).predict(probe), choice.predict(probe)
    ):
        raise ValueError("Reloaded choice model produces different predictions")

    print("Scoring make predictions, small jumps, and historical choice support ...", flush=True)
    readiness_metrics, ready_saved = _evaluate_candidate(returning, frames, ready, train_count)
    spline_metrics, spline_saved = _evaluate_candidate(returning, frames, spline, train_count)
    results = {
        name: smooth_report["models"][name] for name in (REFERENCE, COMPACT_CONTROL, LINEAR_CURVE)
    }
    results[READINESS] = {
        **readiness_metrics,
        "small_jump_by_previous_result": _small_jump_checks(frames, ready),
    }
    results[SPLINE] = {
        **spline_metrics,
        "small_jump_by_previous_result": _smooth_small_jump_checks(frames, spline),
    }
    metadata = {
        "provenance": provenance,
        "prior_policy": policy,
        "source_artifacts": [effort_report["model_artifact"], smooth_report["model_artifact"]],
        "readiness": {"prior_sd": READINESS_SD, "quadrature_order": QUADRATURE_ORDER},
        "spline": {
            "knots": SPLINE_KNOTS,
            "transition_width": SPLINE_WIDTH,
            "booster": smooth_report["settings"]["compact_booster"],
        },
        "choice": {
            "jump_breaks": JUMP_BREAKS,
            "jump_labels": JUMP_LABELS,
            "low_probability": LOW_CHOICE_PROBABILITY,
            "trees": CHOICE_TREES,
            "leaf_cap": CHOICE_LEAVES,
        },
        "selection": {
            "split": "val",
            "metric": "raw_log_loss",
            "model": select_context_model(results),
        },
    }
    report = {
        **metadata,
        "models": results,
        "choice_evaluation": _choice_audit(frames, choice, frequencies, reference, spline),
    }
    write_attempt_artifacts(
        output_dir,
        bundle={
            **metadata,
            "models": {READINESS: ready_saved, SPLINE: spline_saved, "weight_choice": chosen_model},
            "choice_frequency_counts": frequencies.tolist(),
        },
        report=report,
        model_filename=MODEL_FILENAME,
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

"""Run independent targeted weighting, recency weighting, and blending comparisons."""

import argparse
import hashlib
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from attempt_lab.config import PROCESSED_DIR, TRAIN_END_DATE
from attempt_lab.eval.attempt_backtest import (
    load_attempt_artifact,
    load_attempt_inputs,
    write_attempt_artifacts,
)
from attempt_lab.eval.attempt_effort import CALIBRATION_CHECK_START
from attempt_lab.eval.attempt_effort import CHALLENGER as REFERENCE
from attempt_lab.eval.attempt_effort import EVALUATION_FILENAME as EFFORT_REPORT
from attempt_lab.eval.attempt_reliability import SMALL_DL3_JUMP, _summarize_small_jumps
from attempt_lab.eval.attempt_stage1_v2 import EARLY_STOP_CUTOFF, attach_s1v2_context
from attempt_lab.eval.attempts import (
    eligible_attempts,
    load_candidates,
    score_load_sweep,
    score_probabilities,
)
from attempt_lab.eval.longitudinal import HAS_HISTORY
from attempt_lab.eval.model_alternatives import EVALUATION_FILENAME as ALTERNATIVES_REPORT
from attempt_lab.eval.model_alternatives import READINESS, attach_readiness_context
from attempt_lab.eval.strength_v2 import V2_PRIOR_FILENAME
from attempt_lab.models.monotonic import (
    ALL_MONOTONE_CONSTRAINTS,
    DYNAMIC_LOAD_CONSTRAINTS,
    IsotonicCalibration,
    MonotonicAttemptModel,
    fit_attempt_model,
)
from attempt_lab.models.strength import DAYS_PER_YEAR

EXPERIMENTS = ("small-jump", "recency", "blend")
WEIGHT_COLUMN = "_training_weight"
SMALL_JUMP_MULTIPLIER = 2.0
RECENCY_HALF_LIFE_YEARS = 5.0
EXPERIMENT_SETTINGS = {
    "small-jump": {"small_jump_relative_weight": SMALL_JUMP_MULTIPLIER},
    "recency": {"half_life_years": RECENCY_HALF_LIFE_YEARS, "training_end": TRAIN_END_DATE},
    "blend": {"reference_fraction": 0.5, "readiness_fraction": 0.5},
}


def training_weights(train: pl.DataFrame, experiment: str) -> pl.Series:
    if experiment == "small-jump":
        weight = (
            pl.when(SMALL_DL3_JUMP & pl.col("prev_made").is_in([0, 1]))
            .then(SMALL_JUMP_MULTIPLIER)
            .otherwise(1.0)
        )
    elif experiment == "recency":
        days = (pl.col("Date") - pl.lit(date.fromisoformat(TRAIN_END_DATE))).dt.total_days()
        weight = 2 ** (days / (RECENCY_HALF_LIFE_YEARS * DAYS_PER_YEAR))
    else:
        raise ValueError(f"No training weights for {experiment}")
    return train.select((weight / weight.mean()).alias(WEIGHT_COLUMN)).to_series()


def _scores(frame: pl.DataFrame, raw: np.ndarray, calibrated: np.ndarray) -> dict:
    made = frame["made"].to_numpy()
    small = frame.select(SMALL_DL3_JUMP.fill_null(False)).to_series().to_numpy()
    return {
        "attempts": frame.height,
        "raw": score_probabilities(made, raw),
        "pooled": score_probabilities(made, calibrated),
        "small_jump_by_previous_result": _summarize_small_jumps(
            frame.select("made", "prev_made").filter(small), calibrated[small]
        ),
    }


def _predict_member(
    model: MonotonicAttemptModel, frames: dict[str, pl.DataFrame], grids: dict[str, pl.DataFrame]
) -> dict[str, np.ndarray]:
    val_raw = model.predict_raw(frames["val"])
    test_raw = model.predict_raw(frames["test"])
    early = (frames["val"]["Date"] < CALIBRATION_CHECK_START).to_numpy()
    early_calibration = IsotonicCalibration.fit(
        val_raw[early], frames["val"]["made"].to_numpy()[early]
    )
    result = {
        "val_raw": val_raw,
        "test_raw": test_raw,
        "late_val_calibrated": early_calibration.predict(val_raw[~early]),
        "test_calibrated": model.calibration.predict(test_raw),
    }
    for split, grid in grids.items():
        raw = model.predict_raw(grid)
        result[split + "_grid_raw"] = raw
        result[split + "_grid_calibrated"] = model.calibration.predict(raw)
    return result


def _evaluate_predictions(
    predictions: dict[str, np.ndarray],
    frames: dict[str, pl.DataFrame],
    grids: dict[str, pl.DataFrame],
) -> dict:
    late = (frames["val"]["Date"] >= CALIBRATION_CHECK_START).to_numpy()
    val_raw = score_probabilities(frames["val"]["made"].to_numpy(), predictions["val_raw"])
    test = frames["test"]
    raw, calibrated = predictions["test_raw"], predictions["test_calibrated"]
    test_years = test["Date"].dt.year().to_numpy()
    results = {
        "2024_raw": val_raw,
        "late_2024": _scores(
            frames["val"].filter(late),
            predictions["val_raw"][late],
            predictions["late_val_calibrated"],
        ),
        "2025_2026": _scores(test, raw, calibrated),
    }
    for year in sorted(set(test_years)):
        mask = test_years == year
        results[str(year)] = _scores(test.filter(mask), raw[mask], calibrated[mask])
    sweeps = {}
    for split, grid in grids.items():
        sweeps[split] = {
            kind: score_load_sweep(grid, predictions[f"{split}_grid_{kind}"])
            for kind in ("raw", "calibrated")
        }
        if any(result["increasing_pairs"] for result in sweeps[split].values()):
            raise ValueError(f"Probability increased on the {split} load sweep")
    return {"periods": results, "load_sweeps": sweeps}


def run_backtest(experiment: str, processed_dir: Path, output_dir: Path) -> dict:
    import lightgbm as lgb

    settings = EXPERIMENT_SETTINGS[experiment]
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
    if effort_report["lightgbm_version"] != lgb.__version__:
        raise ValueError("Reference LightGBM version differs")
    reference_saved = effort_bundle["models"][REFERENCE]
    reference = MonotonicAttemptModel.from_dict(reference_saved)
    source_artifacts = [effort_report["model_artifact"]]
    candidate_weight_summary = None

    print(f"Building the {experiment} comparison cohort ...", flush=True)
    if experiment == "blend":
        alternatives_report, alternatives_bundle = load_attempt_artifact(
            processed_dir,
            ALTERNATIVES_REPORT,
            provenance=provenance,
            prior_policy=policy,
            build_target="model-alternatives",
        )
        if alternatives_report["source_artifacts"][0] != source_artifacts[0]:
            raise ValueError("Readiness and reference artifacts use different base models")
        source_artifacts.append(alternatives_report["model_artifact"])
        challenger_saved = alternatives_bundle["models"][READINESS]
        challenger = MonotonicAttemptModel.from_dict(challenger_saved)
        returning = attach_readiness_context(attempts, processed_dir=processed_dir).filter(
            pl.col("split").is_in(["val", "test"])
        )
    else:
        returning = attach_s1v2_context(attempts, processed_dir=processed_dir).filter(HAS_HISTORY)
    eligible = eligible_attempts(returning).collect()
    frames = {split: eligible.filter(pl.col("split") == split) for split in ("val", "test")}
    source = effort_report["models"][REFERENCE]
    if any(
        frame.height != source["raw"]["splits"][split]["observed"]["attempts"]
        for split, frame in frames.items()
    ):
        raise ValueError("History-eligible evaluation cohort differs from the reference")

    if experiment != "blend":
        train = eligible.filter(pl.col("split") == "train")
        train = pl.concat(
            [
                train.filter(pl.col("Date") < EARLY_STOP_CUTOFF),
                train.filter(pl.col("Date") >= EARLY_STOP_CUTOFF),
            ]
        )
        if train.height != source["training_attempts"]:
            raise ValueError("Training cohort differs from the reference")
        weights = training_weights(train, experiment)
        candidate_weight_summary = {
            "attempts": train.height,
            "min": weights.min(),
            "max": weights.max(),
            "mean": weights.mean(),
            "effective_attempts": float(weights.sum() ** 2 / (weights**2).sum()),
        }
        print(f"Fitting {experiment} on the same {train.height:,} attempts ...", flush=True)
        names = reference.booster.feature_name()
        challenger = fit_attempt_model(
            train.with_columns(weights),
            frames["val"],
            context_features=tuple(name for name in names if name not in ALL_MONOTONE_CONSTRAINTS),
            extra_load_features=tuple(name for name in names if name in DYNAMIC_LOAD_CONSTRAINTS),
            federation_vocab=reference.federation_vocab,
            training_weight_column=WEIGHT_COLUMN,
            **effort_report["settings"],
        )
        del train
        challenger_saved = challenger.to_dict()
    del eligible
    grids = {split: load_candidates(frame) for split, frame in frames.items()}
    print("Scoring paired predictions and sweeps ...", flush=True)
    baseline = _predict_member(reference, frames, grids)
    if not np.isclose(
        score_probabilities(frames["test"]["made"].to_numpy(), baseline["test_calibrated"])[
            "log_loss"
        ],
        source["calibrated"]["splits"]["test"]["observed"]["log_loss"],
        rtol=1e-12,
    ):
        raise ValueError("Reference predictions do not reproduce the frozen benchmark")
    reloaded = MonotonicAttemptModel.from_dict(challenger_saved)
    probe = frames["val"].head(256)
    if not np.array_equal(reloaded.predict_raw(probe), challenger.predict_raw(probe)):
        raise ValueError("Reloaded challenger produces different predictions")
    compared = _predict_member(challenger, frames, grids)
    if experiment == "blend":
        compared = {key: (baseline[key] + values) / 2 for key, values in compared.items()}
    metadata = {
        "experiment": experiment,
        "settings": settings,
        "provenance": provenance,
        "prior_policy": policy,
        "source_artifacts": source_artifacts,
        "lightgbm_version": lgb.__version__,
        "early_calibration_end_exclusive": CALIBRATION_CHECK_START.isoformat(),
        "training_weights": candidate_weight_summary,
    }
    report = {
        **metadata,
        "reference": _evaluate_predictions(baseline, frames, grids),
        "challenger": _evaluate_predictions(compared, frames, grids),
    }
    stem = "training_" + experiment.replace("-", "_")
    write_attempt_artifacts(
        output_dir,
        bundle={
            **metadata,
            "models": {"reference": reference_saved, "challenger": challenger_saved},
        },
        model_filename=f"{stem}_models.json",
        report=report,
        report_filename=f"{stem}_evaluation.json",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output_dir = args.output_dir or args.processed_dir
    report = run_backtest(args.experiment, args.processed_dir, output_dir)
    print(f"Wrote {args.experiment} evaluation and {report['model_artifact']['filename']}")


if __name__ == "__main__":
    main()

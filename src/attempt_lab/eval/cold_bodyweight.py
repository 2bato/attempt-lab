"""Compare bodyweight-aware cold-start strength and opener predictions."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from attempt_lab.config import MEETS_PARQUET, PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import (
    ATTEMPT_KEYS,
    attach_strength_prior,
    load_attempt_artifact,
    load_attempt_inputs,
    score_by_slot,
    write_attempt_artifacts,
)
from attempt_lab.eval.attempt_context import EVALUATION_FILENAME as CONTEXT_REPORT
from attempt_lab.eval.attempt_history import (
    COMPLETED_LIFT_FEATURES,
    SAME_LIFT_FEATURES,
    attach_completed_lifts,
    attach_same_lift_history,
)
from attempt_lab.eval.attempts import eligible_attempts, score_probabilities
from attempt_lab.eval.monotonic import fit_and_evaluate
from attempt_lab.eval.strength import PRIOR_FILENAME, score_normal
from attempt_lab.models.age import AGE_BANDWIDTH_YEARS, MIN_WEIGHTED_AGE_SUPPORT
from attempt_lab.models.cold_bodyweight import (
    BODYWEIGHT_MEAN_COLUMN,
    MAX_BODYWEIGHT_Z,
    add_cold_start_bodyweight_prior,
)
from attempt_lab.models.cold_start import AGE_MEAN_COLUMN
from attempt_lab.models.monotonic import BOOSTING_ROUNDS, PARAMETERS, MonotonicAttemptModel
from attempt_lab.models.strength import lift_outcomes

SOURCE_VARIANT = "completed_lifts"
PRIOR_VARIANT = "with_cold_start_bodyweight"
WEIGHT_PRIOR_FILENAME = "cold_start_bodyweight_priors.parquet"
MODEL_FILENAME = "cold_bodyweight_attempt_model.json"
EVALUATION_FILENAME = "cold_bodyweight_evaluation.json"


def _cold_start_lifts(processed_dir: Path) -> pl.DataFrame:
    previous_priors = (
        pl.scan_parquet(processed_dir / PRIOR_FILENAME)
        .filter(pl.col("gap_days").is_null())
        .select(*ATTEMPT_KEYS, "gap_days", "gap_sd_kg", AGE_MEAN_COLUMN)
    )
    lifts = lift_outcomes(pl.scan_parquet(processed_dir / MEETS_PARQUET.name))
    cold = lifts.join(previous_priors, on=ATTEMPT_KEYS, how="inner", validate="1:1").collect()
    return add_cold_start_bodyweight_prior(cold)


def _score_strength(cold: pl.DataFrame) -> dict:
    scores = {}
    for split in ("val", "test"):
        frame = cold.filter(pl.col("split") == split, pl.col("best_kg").is_not_null())
        if frame.is_empty():
            raise ValueError(f"No observed cold-start bests in the {split} split")
        best = frame["best_kg"].to_numpy()
        sd = frame["gap_sd_kg"].to_numpy()
        scores[split] = {
            "observed_bests": frame.height,
            "adjusted_bests": frame.filter(
                pl.col(AGE_MEAN_COLUMN) != pl.col(BODYWEIGHT_MEAN_COLUMN)
            ).height,
            "age_only": score_normal(best, frame[AGE_MEAN_COLUMN].to_numpy(), sd),
            "with_bodyweight": score_normal(best, frame[BODYWEIGHT_MEAN_COLUMN].to_numpy(), sd),
        }
    return scores


def bodyweight_context(
    contexts: pl.DataFrame, cold_priors: pl.DataFrame, reference_variant: str
) -> pl.DataFrame:
    return contexts.join(cold_priors, on=ATTEMPT_KEYS, how="left", validate="1:1").with_columns(
        pl.coalesce(BODYWEIGHT_MEAN_COLUMN, reference_variant).alias(PRIOR_VARIANT)
    )


def _score_cold_openers(attempts: pl.LazyFrame, cold_priors: pl.DataFrame, saved: dict) -> dict:
    eligible = (
        eligible_attempts(attempts)
        .filter(pl.col("attempt_num") == 1)
        .join(cold_priors.select(ATTEMPT_KEYS).lazy(), on=ATTEMPT_KEYS, how="semi")
    )
    model = MonotonicAttemptModel.from_dict(saved)
    scores = {}
    for split in ("val", "test"):
        frame = eligible.filter(pl.col("split") == split).collect()
        if frame.is_empty():
            raise ValueError(f"No scored cold-start openers in the {split} split")
        made = frame["made"].to_numpy()
        raw = model.predict_raw(frame)
        calibrated = model.calibrate(frame, raw)
        scores[split] = {
            "raw": score_probabilities(made, raw),
            "calibrated": score_probabilities(made, calibrated),
            "calibrated_by_slot": score_by_slot(frame, calibrated),
        }
    return scores


def run_backtest(processed_dir: Path, output_dir: Path) -> dict:
    import lightgbm as lgb

    attempts, contexts, prior_policy, provenance = load_attempt_inputs(processed_dir)
    source, source_bundle = load_attempt_artifact(
        processed_dir,
        CONTEXT_REPORT,
        provenance=provenance,
        prior_policy=prior_policy,
        build_target="attempt-context",
    )
    tree_parameters = {
        key: value for key, value in PARAMETERS.items() if key != "monotone_constraints"
    }
    if (
        source["tree_parameters"] != tree_parameters
        or source["boosting_rounds"] != BOOSTING_ROUNDS
        or source["lightgbm_version"] != lgb.__version__
    ):
        raise ValueError("Reference booster settings differ. Run `make attempt-context` first.")

    cold = _cold_start_lifts(processed_dir)
    strength_scores = _score_strength(cold)
    cold_priors = cold.select(*ATTEMPT_KEYS, BODYWEIGHT_MEAN_COLUMN).sort(ATTEMPT_KEYS)
    reference_variant = source_bundle["prior_variant"]
    candidate = bodyweight_context(contexts, cold_priors, reference_variant)
    same_lift = attach_same_lift_history(attempts)
    reference = attach_completed_lifts(
        attach_strength_prior(same_lift, contexts, reference_variant)
    )
    challenger = attach_completed_lifts(attach_strength_prior(same_lift, candidate, PRIOR_VARIANT))

    print("Training and calibrating the opener-probability challenger ...", flush=True)
    summary, model = fit_and_evaluate(
        challenger, context_features=SAME_LIFT_FEATURES + COMPLETED_LIFT_FEATURES
    )
    opener_scores = {
        "age_only": _score_cold_openers(
            reference, cold_priors, source_bundle["models"][SOURCE_VARIANT]
        ),
        "with_bodyweight": _score_cold_openers(challenger, cold_priors, model),
    }
    selection = {
        "split": "val",
        "metric": "cold_opener_raw_log_loss",
        "model": min(opener_scores, key=lambda name: opener_scores[name]["val"]["raw"]["log_loss"]),
    }
    report = {
        "provenance": provenance,
        "prior_policy": prior_policy,
        "source_artifact": source["model_artifact"],
        "source_variant": SOURCE_VARIANT,
        "bodyweight_fit": {
            "age_bandwidth_years": AGE_BANDWIDTH_YEARS,
            "min_weighted_support": MIN_WEIGHTED_AGE_SUPPORT,
            "max_bodyweight_z": MAX_BODYWEIGHT_Z,
        },
        "strength": strength_scores,
        "selection": selection,
        "cold_openers": opener_scores,
        "attempt_models": {
            "age_only": source["models"][SOURCE_VARIANT],
            "with_bodyweight": summary,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as storage:
        directory = Path(storage)
        prior_path = directory / WEIGHT_PRIOR_FILENAME
        cold_priors.write_parquet(prior_path, compression="zstd")
        with prior_path.open("rb") as source_file:
            prior_hash = hashlib.file_digest(source_file, "sha256").hexdigest()
        prior_artifact = {
            "filename": WEIGHT_PRIOR_FILENAME,
            "sha256": prior_hash,
            "rows": cold_priors.height,
        }
        report["bodyweight_priors"] = prior_artifact
        bundle = {
            "provenance": provenance,
            "prior_policy": prior_policy,
            "prior_variant": PRIOR_VARIANT,
            "bodyweight_priors": prior_artifact,
            "selection": selection,
            "model": model,
        }
        write_attempt_artifacts(
            directory,
            bundle=bundle,
            model_filename=MODEL_FILENAME,
            report=report,
            report_filename=EVALUATION_FILENAME,
        )
        for name in (WEIGHT_PRIOR_FILENAME, MODEL_FILENAME, EVALUATION_FILENAME):
            (directory / name).replace(output_dir / name)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output_dir = args.output_dir or args.processed_dir
    run_backtest(args.processed_dir, output_dir)
    print(f"Wrote cold-start priors, attempt model, and {EVALUATION_FILENAME} in {output_dir}")


if __name__ == "__main__":
    main()

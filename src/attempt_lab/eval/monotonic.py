"""Compare two strength priors under the shared attempt-evaluation protocol."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from attempt_lab.config import ATTEMPTS_PARQUET, MEETS_PARQUET, PROCESSED_DIR
from attempt_lab.eval.attempts import eligible_attempts, evaluate_attempts
from attempt_lab.eval.strength import (
    MODEL_COLUMNS,
    PRIOR_FILENAME,
    REPORT_FILENAME,
    apply_bodyweight_policy,
)
from attempt_lab.models.monotonic import (
    BOOSTING_ROUNDS,
    FEATURE_CONSTRAINTS,
    PARAMETERS,
    PROBABILITY_FLOOR,
    MonotonicAttemptModel,
    fit_attempt_model,
)
from attempt_lab.models.return_age import RETURN_AGE_FACTOR

MODEL_FILENAME = "monotonic_attempt_models.json"
EVALUATION_FILENAME = "monotonic_attempt_evaluation.json"
PRIOR_VARIANTS = ("without_return_age", "with_return_age")
ATTEMPT_KEYS = ["meet_entry_id", "lift"]
MEET_IDENTITY = ["meet_entry_id", "Name", "Date", "split"]


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _strength_contexts(priors: pl.DataFrame, policy: dict) -> pl.DataFrame:
    priors = apply_bodyweight_policy(priors, policy["bodyweight_by_direction"])
    mean = (
        pl.when(pl.col("gap_days").is_null())
        .then(pl.col(MODEL_COLUMNS[policy["cold_start_model"]][0]))
        .otherwise(pl.col("selected_mean_kg"))
    )
    return priors.select(
        *ATTEMPT_KEYS,
        pl.col("gap_sd_kg").alias("strength_sd_kg"),
        mean.alias("without_return_age"),
        (mean * pl.col(RETURN_AGE_FACTOR)).alias("with_return_age"),
    )


def _assert_matching_meets(attempts: pl.LazyFrame, meets_path: Path) -> None:
    attempt_meets = attempts.select(MEET_IDENTITY).unique().collect()
    meets = pl.read_parquet(meets_path, columns=MEET_IDENTITY)
    if (
        attempt_meets.height != meets.height
        or not attempt_meets.join(meets, on=MEET_IDENTITY, how="anti").is_empty()
    ):
        raise ValueError("Attempts and meets are from different ETL builds. Run `make etl`.")


def _fit_and_evaluate(attempts: pl.LazyFrame) -> tuple[dict, dict]:
    eligible = eligible_attempts(attempts)
    columns = [
        "weight_kg",
        "strength_mean_kg",
        "strength_sd_kg",
        "prev_weight_kg",
        "prev_made",
        "attempt_num",
        "lift",
        "made",
    ]
    train = eligible.filter(pl.col("split") == "train").select(columns).collect()
    val = eligible.filter(pl.col("split") == "val").select(columns).collect()
    model = fit_attempt_model(train, val)
    train_attempts = train.height
    del train

    saved = model.to_dict()
    reloaded = MonotonicAttemptModel.from_dict(saved)
    probe = val.head(512).drop("made")
    if not np.array_equal(reloaded.predict(probe), model.predict(probe)):
        raise ValueError("Reloaded attempt model produces different predictions")

    raw = evaluate_attempts(attempts, model.predict_raw)
    calibrated = evaluate_attempts(attempts, model.predict)
    for stage, evaluation in (("raw", raw), ("calibrated", calibrated)):
        for split, results in evaluation["splits"].items():
            increases = results["load_sweep"]["increasing_pairs"]
            if increases:
                raise ValueError(f"{increases} probability increases in the {split} {stage} sweep")

    return {
        "training_attempts": train_attempts,
        "calibration_attempts": val.height,
        "calibration_knots": model.calibration.scores.size,
        "raw": raw,
        "calibrated": calibrated,
    }, saved


def run_backtest(processed_dir: Path, output_dir: Path) -> dict:
    import lightgbm as lgb

    meets_path = processed_dir / MEETS_PARQUET.name
    attempts_path = processed_dir / ATTEMPTS_PARQUET.name
    priors_path = processed_dir / PRIOR_FILENAME
    strength_report = json.loads((processed_dir / REPORT_FILENAME).read_text(encoding="utf-8"))
    meets_hash = _sha256(meets_path)
    if meets_hash != strength_report["meets_parquet_sha256"]:
        raise ValueError("Strength priors are from a different meet snapshot. Run `make strength`.")
    prior_policy = {
        "bodyweight_by_direction": strength_report["bodyweight"]["selection"]["by_direction"],
        "cold_start_model": strength_report["cold_start_age"]["selection"]["model"],
    }
    attempts = pl.scan_parquet(attempts_path)
    _assert_matching_meets(attempts, meets_path)
    contexts = _strength_contexts(pl.read_parquet(priors_path), prior_policy)
    provenance = {
        "meets_parquet_sha256": meets_hash,
        "attempts_parquet_sha256": _sha256(attempts_path),
        "strength_priors_parquet_sha256": _sha256(priors_path),
        "strength_protocol_version": strength_report["protocol_version"],
    }
    models = {}
    results = {}
    for variant in PRIOR_VARIANTS:
        print(f"Fitting and evaluating {variant} ...", flush=True)
        context = contexts.select(
            *ATTEMPT_KEYS, "strength_sd_kg", pl.col(variant).alias("strength_mean_kg")
        ).lazy()
        joined = attempts.join(context, on=ATTEMPT_KEYS, how="left", validate="m:1")
        results[variant], models[variant] = _fit_and_evaluate(joined)

    bundle = {"provenance": provenance, "prior_policy": prior_policy, "models": models}
    report = {
        "model": "monotonic_lightgbm",
        "lightgbm_version": lgb.__version__,
        "provenance": provenance,
        "prior_policy": prior_policy,
        "feature_constraints": FEATURE_CONSTRAINTS,
        "parameters": PARAMETERS,
        "boosting_rounds": BOOSTING_ROUNDS,
        "calibration": {"fit_split": "val", "method": "isotonic", "floor": PROBABILITY_FLOOR},
        "models": results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        directory = Path(temp_dir)
        model_path = directory / MODEL_FILENAME
        model_path.write_text(json.dumps(bundle, allow_nan=False) + "\n", encoding="utf-8")
        report["model_artifact"] = {"filename": MODEL_FILENAME, "sha256": _sha256(model_path)}
        report_path = directory / EVALUATION_FILENAME
        report_path.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        model_path.replace(output_dir / MODEL_FILENAME)
        report_path.replace(output_dir / EVALUATION_FILENAME)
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

"""Compare two strength priors under the shared attempt-evaluation protocol."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from attempt_lab.config import PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import (
    assert_monotonic,
    attach_strength_prior,
    load_attempt_inputs,
    write_attempt_artifacts,
)
from attempt_lab.eval.attempts import eligible_attempts, evaluate_attempts
from attempt_lab.models.monotonic import (
    BOOSTING_ROUNDS,
    FEATURE_CONSTRAINTS,
    PARAMETERS,
    PROBABILITY_FLOOR,
    MonotonicAttemptModel,
    fit_attempt_model,
)

MODEL_FILENAME = "monotonic_attempt_models.json"
EVALUATION_FILENAME = "monotonic_attempt_evaluation.json"
PRIOR_VARIANTS = ("without_return_age", "with_return_age")


def fit_and_evaluate(
    attempts: pl.LazyFrame,
    *,
    context_features: tuple[str, ...] = (),
    boosting_rounds: int = BOOSTING_ROUNDS,
    num_leaves: int = PARAMETERS["num_leaves"],
) -> tuple[dict, dict]:
    eligible = eligible_attempts(attempts)
    columns = [
        "weight_kg",
        "strength_mean_kg",
        "strength_sd_kg",
        "prev_weight_kg",
        "prev_made",
        "attempt_num",
        "lift",
        *context_features,
        "made",
    ]
    train = eligible.filter(pl.col("split") == "train").select(columns).collect()
    val = eligible.filter(pl.col("split") == "val").select(columns).collect()
    model = fit_attempt_model(
        train,
        val,
        context_features=context_features,
        boosting_rounds=boosting_rounds,
        num_leaves=num_leaves,
    )
    train_attempts = train.height
    del train

    saved = model.to_dict()
    reloaded = MonotonicAttemptModel.from_dict(saved)
    probe = val.head(512).drop("made")
    if not np.array_equal(reloaded.predict(probe), model.predict(probe)):
        raise ValueError("Reloaded attempt model produces different predictions")

    raw = evaluate_attempts(attempts, model.predict_raw)
    calibrated = evaluate_attempts(attempts, model.predict)
    assert_monotonic({"raw": raw, "calibrated": calibrated})

    return {
        "training_attempts": train_attempts,
        "calibration_attempts": val.height,
        "calibration_knots": model.calibration.scores.size,
        "raw": raw,
        "calibrated": calibrated,
    }, saved


def run_backtest(processed_dir: Path, output_dir: Path) -> dict:
    import lightgbm as lgb

    attempts, contexts, prior_policy, provenance = load_attempt_inputs(processed_dir)
    models = {}
    results = {}
    for variant in PRIOR_VARIANTS:
        print(f"Fitting and evaluating {variant} ...", flush=True)
        joined = attach_strength_prior(attempts, contexts, variant)
        results[variant], models[variant] = fit_and_evaluate(joined)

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

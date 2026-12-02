"""Fit and evaluate the structural capacity model on the shared attempt protocol."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from attempt_lab.config import LIFTS, PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import (
    ATTEMPT_KEYS,
    assert_monotonic,
    attach_strength_prior,
    load_attempt_inputs,
    write_attempt_artifacts,
)
from attempt_lab.eval.attempts import eligible_attempts, evaluate_attempts
from attempt_lab.models.monotonic import PROBABILITY_FLOOR, IsotonicCalibration
from attempt_lab.models.structural import (
    QUADRATURE_ORDER,
    STATE_COLUMNS,
    CapacityParameters,
    StructuralAttemptModel,
    capacity_probabilities,
    state_matrix,
)

MODEL_FILENAME = "structural_attempt_model.json"
EVALUATION_FILENAME = "structural_attempt_evaluation.json"
PRIOR_VARIANT = "without_return_age"
FIT_ROWS_PER_GROUP = 10_000
FIT_SEED = 42
INITIAL_PARAMETERS = (1.0, 1.0, 0.08)
FIT_BOUNDS = [(0.65, 1.35), (0.05, 2.5), (0.005, 0.35)]


def attach_opener_evidence(attempts: pl.LazyFrame) -> pl.LazyFrame:
    """Expose the opener only at attempt three. The ETL already records the previous slot."""
    openers = attempts.filter(
        pl.col("attempt_num") == 1, pl.col("is_taken"), pl.col("made").is_in([0, 1])
    ).select(
        *ATTEMPT_KEYS,
        (pl.col("attempt_num") + 2).alias("attempt_num"),
        pl.col("weight_kg").alias("opener_weight_kg"),
        pl.col("made").alias("opener_made"),
    )
    return attempts.join(openers, on=[*ATTEMPT_KEYS, "attempt_num"], how="left", validate="m:1")


def _training_log_loss(coefficients: np.ndarray, states: np.ndarray, made: np.ndarray) -> float:
    p = capacity_probabilities(states, CapacityParameters(*coefficients))
    p = np.clip(p, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    return float(-np.mean(np.where(made == 1, np.log(p), np.log1p(-p))))


def _fit_capacities(eligible: pl.LazyFrame) -> tuple[StructuralAttemptModel, dict]:
    train = (
        eligible.filter(pl.col("split") == "train")
        .select(*STATE_COLUMNS, *ATTEMPT_KEYS, "attempt_num", "made")
        .with_columns(pl.struct(*ATTEMPT_KEYS, "attempt_num").hash(seed=FIT_SEED).alias("_hash"))
        .sort("_hash", "meet_entry_id")
        .group_by("lift", "attempt_num")
        .head(FIT_ROWS_PER_GROUP)
        .sort("lift", "attempt_num", "_hash", "meet_entry_id")
        .collect()
    )
    parameters = {}
    fit_results = {}
    for lift in LIFTS:
        rows = train.filter(pl.col("lift") == lift)
        if rows["made"].n_unique() != 2:
            raise ValueError(f"Fitting {lift} requires made and missed attempts in training")
        matrix = state_matrix(rows)
        made = rows["made"].to_numpy()

        result = minimize(
            _training_log_loss,
            INITIAL_PARAMETERS,
            args=(matrix, made),
            method="L-BFGS-B",
            bounds=FIT_BOUNDS,
            options={"maxiter": 80, "ftol": 1e-9},
        )
        if not result.success:
            raise ValueError(f"Capacity fit for {lift} failed: {result.message}")
        parameters[lift] = CapacityParameters(*(float(value) for value in result.x))
        fit_results[lift] = {
            "attempts": rows.height,
            "log_loss": float(result.fun),
            "iterations": int(result.nit),
        }
        print(f"Fitted {lift} capacity on {rows.height:,} attempts", flush=True)
    return StructuralAttemptModel(parameters), fit_results


def run_backtest(processed_dir: Path, output_dir: Path) -> dict:
    attempts, contexts, prior_policy, provenance = load_attempt_inputs(processed_dir)
    attempts = attach_strength_prior(attach_opener_evidence(attempts), contexts, PRIOR_VARIANT)
    eligible = eligible_attempts(attempts)
    print("Fitting latent-capacity parameters ...", flush=True)
    model, fit_results = _fit_capacities(eligible)
    validation = (
        eligible.filter(pl.col("split") == "val").select(*STATE_COLUMNS, "lift", "made").collect()
    )
    scores = model.predict_raw(validation)
    model = replace(
        model, calibration=IsotonicCalibration.fit(scores, validation["made"].to_numpy())
    )
    saved = model.to_dict()
    probe = validation.head(512).drop("made")
    if not np.array_equal(
        StructuralAttemptModel.from_dict(saved).predict(probe), model.predict(probe)
    ):
        raise ValueError("Reloaded structural model produces different predictions")

    print("Scoring without updates, with updates, and with calibration ...", flush=True)
    evaluations = {
        "without_updates": evaluate_attempts(
            attempts, lambda states: model.predict_raw(states, update=False)
        ),
        "raw": evaluate_attempts(attempts, model.predict_raw),
        "calibrated": evaluate_attempts(attempts, model.predict),
    }
    assert_monotonic(evaluations)
    bundle = {
        "provenance": provenance,
        "prior_policy": prior_policy,
        "prior_variant": PRIOR_VARIANT,
        "model": saved,
    }
    report = {
        "model": "structural_latent_capacity",
        "provenance": provenance,
        "prior_policy": prior_policy,
        "prior_variant": PRIOR_VARIANT,
        "quadrature_order": QUADRATURE_ORDER,
        "fit": {
            "split": "train",
            "seed": FIT_SEED,
            "attempts_per_lift_and_slot": FIT_ROWS_PER_GROUP,
            "initial_parameters": INITIAL_PARAMETERS,
            "bounds": FIT_BOUNDS,
            "by_lift": fit_results,
        },
        "parameters": saved["parameters"],
        "calibration": {
            "fit_split": "val",
            "method": "isotonic",
            "floor": PROBABILITY_FLOOR,
            "attempts": validation.height,
            "knots": model.calibration.scores.size,
        },
        "evaluations": evaluations,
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

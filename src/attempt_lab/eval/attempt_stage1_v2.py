"""Evaluate Stage 2 with Stage 1 v2 heteroscedastic priors, career-PR ratios, and tuning."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import polars as pl

from attempt_lab.config import MEETS_PARQUET, PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import (
    ATTEMPT_KEYS,
    load_attempt_artifact,
    load_attempt_inputs,
    write_attempt_artifacts,
)
from attempt_lab.eval.attempt_context import PRIOR_VARIANT, select_context_model
from attempt_lab.eval.attempt_history import (
    attach_completed_lifts,
    attach_same_lift_history,
)
from attempt_lab.eval.attempt_v2 import (
    EVALUATION_FILENAME as V2_REPORT,
)
from attempt_lab.eval.attempt_v2 import (
    EXTRA_CONTEXT_FEATURES,
    JUMP_LOAD_FEATURES,
    V2_BOOSTING_ROUNDS,
    V2_NUM_LEAVES,
    _evaluate_candidate,
    _load_response_diagnostics,
)
from attempt_lab.eval.attempts import eligible_attempts
from attempt_lab.eval.longitudinal import HAS_HISTORY, MEET_DAY_FEATURES
from attempt_lab.eval.strength import PRIOR_FILENAME
from attempt_lab.eval.strength_v2 import (
    V2_PRIOR_FILENAME,
)
from attempt_lab.eval.strength_v2 import (
    V2_REPORT_FILENAME as STRENGTH_V2_REPORT,
)
from attempt_lab.models.longitudinal import HISTORY_FEATURES, attach_longitudinal_history
from attempt_lab.models.monotonic import (
    ALL_MONOTONE_CONSTRAINTS,
    PARAMETERS,
    PROBABILITY_FLOOR,
    build_federation_vocab,
    fit_attempt_model,
    load_monotonic_model,
)

MODEL_FILENAME = "attempt_s1v2_models.json"
EVALUATION_FILENAME = "attempt_s1v2_evaluation.json"
EARLY_STOP_CUTOFF = date(2023, 1, 1)

S1V2_EXTRA_LOAD = JUMP_LOAD_FEATURES + ("weight_over_career_pr",)
S1V2_CONTEXT = (
    EXTRA_CONTEXT_FEATURES
    + (
        "career_pr_kg",
        "history_log_volatility",
        "last_meet_bombed_lift",
        "meets_last_365d",
        "prior_squat_best_kg",
        "prior_bench_best_kg",
        "prior_deadlift_best_kg",
        "prior_total_kg",
    )
)


def attach_s1v2_context(
    attempts: pl.LazyFrame,
    *,
    processed_dir: Path,
) -> pl.LazyFrame:
    """Attach Stage 1 v2 priors and rebuild meet-day context and longitudinal history."""
    v2_priors = pl.scan_parquet(processed_dir / V2_PRIOR_FILENAME).select(
        *ATTEMPT_KEYS,
        pl.col("v2_mean_kg").alias("strength_mean_kg"),
        pl.col("v2_sd_kg").alias("strength_sd_kg"),
        "career_pr_kg",
        "history_log_volatility",
        "last_meet_bombed_lift",
        "meets_last_365d",
        "prior_squat_best_kg",
        "prior_bench_best_kg",
        "prior_deadlift_best_kg",
        "prior_total_kg",
    )
    v1_meta = pl.scan_parquet(processed_dir / PRIOR_FILENAME).select(
        *ATTEMPT_KEYS, "gap_days", "bodyweight_ratio"
    )
    meets_meta = (
        pl.scan_parquet(processed_dir / MEETS_PARQUET.name)
        .select(
            "meet_entry_id",
            "age_at_meet",
            "prior_meet_count",
            "days_since_prev_meet",
            "ParentFederation",
        )
        .with_columns(
            (pl.col("ParentFederation") == "IPF").fill_null(False).alias("_parent_ipf")
        )
        .drop("ParentFederation")
    )
    joined = (
        attempts.join(v2_priors, on=ATTEMPT_KEYS, how="left", validate="m:1")
        .join(v1_meta, on=ATTEMPT_KEYS, how="left", validate="m:1")
        .join(meets_meta, on="meet_entry_id", how="left", validate="m:1")
        .with_columns(
            (pl.col("_parent_ipf") | (pl.col("Federation") == "IPF").fill_null(False))
            .cast(pl.Int8)
            .alias("is_ipf_affiliate")
        )
        .drop("_parent_ipf")
    )
    return attach_longitudinal_history(attach_completed_lifts(attach_same_lift_history(joined)))


def run_backtest(processed_dir: Path, output_dir: Path) -> dict:
    import lightgbm as lgb

    attempts, contexts, prior_policy, provenance = load_attempt_inputs(processed_dir)
    v2_report, v2_bundle = load_attempt_artifact(
        processed_dir,
        V2_REPORT,
        provenance=provenance,
        prior_policy=prior_policy,
        build_target="attempt-v2",
    )
    s1v2_report = json.loads((processed_dir / STRENGTH_V2_REPORT).read_text(encoding="utf-8"))
    if s1v2_report["provenance"]["meets_parquet_sha256"] != provenance["meets_parquet_sha256"]:
        raise ValueError(
            "Stage 1 v2 priors are from a different meet snapshot. Run `make strength-v2`."
        )

    print("Building Stage 1 v2 enriched attempt cohort ...", flush=True)
    returning = (
        attach_s1v2_context(attempts, processed_dir=processed_dir)
        .filter(HAS_HISTORY)
        .collect()
        .lazy()
    )
    eligible = eligible_attempts(returning)
    train_df = eligible.filter(pl.col("split") == "train").collect()
    val_df = eligible.filter(pl.col("split") == "val").collect()
    test_df = eligible.filter(pl.col("split") == "test").collect()
    frame_by_split = {"val": val_df, "test": test_df}

    federation_vocab = build_federation_vocab(train_df, min_attempts=5_000)
    full_context = tuple(MEET_DAY_FEATURES) + tuple(HISTORY_FEATURES) + S1V2_CONTEXT

    # Score reference Stage 2 v2 (Stage 1 v1 anchor) using v1 context for apples-to-apples report
    from attempt_lab.eval.attempt_v2 import attach_v2_context

    ref_returning = (
        attach_v2_context(attempts, contexts, processed_dir=processed_dir)
        .filter(HAS_HISTORY)
        .collect()
        .lazy()
    )
    ref_eligible = eligible_attempts(ref_returning)
    ref_splits = {
        "val": ref_eligible.filter(pl.col("split") == "val").collect(),
        "test": ref_eligible.filter(pl.col("split") == "test").collect(),
    }
    ref_model = load_monotonic_model(v2_bundle["models"]["full_context"])
    models = {"v2_s1_v1": ref_model.to_dict()}
    results = {
        "v2_s1_v1": {
            **v2_report["models"]["full_context"],
            "load_response": _load_response_diagnostics(ref_splits, ref_model),
        }
    }

    # Challenger 1: Stage 1 v2 + career PR + extra context at fixed 300/63 capacity
    print("Fitting and evaluating v2_s1_v2_fixed ...", flush=True)
    fixed_model = fit_attempt_model(
        train_df,
        val_df,
        context_features=full_context,
        extra_load_features=S1V2_EXTRA_LOAD,
        federation_vocab=federation_vocab,
        boosting_rounds=V2_BOOSTING_ROUNDS,
        num_leaves=V2_NUM_LEAVES,
        fit_slot_cal=True,
    )
    results["v2_s1_v2_fixed"], models["v2_s1_v2_fixed"] = _evaluate_candidate(
        returning,
        frame_by_split,
        fixed_model,
        train_attempts=train_df.height,
        val_attempts=val_df.height,
    )

    # Challenger 2: Regularized + 2023 early-stopped tuning (keeping 2024 strictly untouched!)
    print("Fitting and evaluating v2_s1_v2_tuned (early-stopped on 2023) ...", flush=True)
    train_pre23 = train_df.filter(pl.col("Date") < EARLY_STOP_CUTOFF)
    train_2023 = train_df.filter(pl.col("Date") >= EARLY_STOP_CUTOFF)
    tuned_model = fit_attempt_model(
        train_pre23,
        val_df,
        context_features=full_context,
        extra_load_features=S1V2_EXTRA_LOAD,
        federation_vocab=federation_vocab,
        boosting_rounds=1_000,
        num_leaves=63,
        learning_rate=0.03,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        early_stop_frame=train_2023,
        early_stopping_rounds=50,
        fit_slot_cal=True,
    )
    results["v2_s1_v2_tuned"], models["v2_s1_v2_tuned"] = _evaluate_candidate(
        returning,
        frame_by_split,
        tuned_model,
        train_attempts=train_df.height,
        val_attempts=val_df.height,
    )
    results["v2_s1_v2_tuned"]["best_iteration"] = tuned_model.booster.num_trees()

    selection = {"split": "val", "metric": "raw_log_loss", "model": select_context_model(results)}
    metadata = {
        "provenance": {
            **provenance,
            "strength_priors_v2_parquet_sha256": s1v2_report["provenance"][
                "strength_priors_v2_parquet_sha256"
            ],
        },
        "prior_policy": prior_policy,
        "prior_variant": PRIOR_VARIANT,
        "history_policy": v2_bundle["history_policy"],
        "source_artifact": v2_report["model_artifact"],
        "federation_vocab": list(federation_vocab),
        "selection": selection,
    }
    report = {
        **metadata,
        "model": "monotonic_lightgbm_with_stage1_v2",
        "lightgbm_version": lgb.__version__,
        "base_parameters": {k: v for k, v in PARAMETERS.items() if k != "monotone_constraints"},
        "calibration": {"fit_split": "val", "method": "isotonic", "floor": PROBABILITY_FLOOR},
        "extra_load_features": {k: ALL_MONOTONE_CONSTRAINTS[k] for k in S1V2_EXTRA_LOAD},
        "extra_context_features": list(S1V2_CONTEXT),
        "coverage": v2_report["coverage"],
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

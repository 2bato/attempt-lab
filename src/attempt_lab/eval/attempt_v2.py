"""Backtest Stage 2 v2 feature and partition upgrades on the history-eligible cohort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from attempt_lab.config import MEETS_PARQUET, PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import (
    ATTEMPT_KEYS,
    assert_monotonic,
    load_attempt_artifact,
    load_attempt_inputs,
    score_by_slot,
    write_attempt_artifacts,
)
from attempt_lab.eval.attempt_context import PRIOR_VARIANT, select_context_model
from attempt_lab.eval.attempts import (
    LOAD_STEP_KG,
    MONOTONICITY_TOLERANCE,
    eligible_attempts,
    evaluate_attempts,
    load_candidates,
    score_probabilities,
)
from attempt_lab.eval.capacity import EVALUATION_FILENAME as CAPACITY_REPORT
from attempt_lab.eval.longitudinal import (
    HAS_HISTORY,
    MEET_DAY_FEATURES,
    attach_history_context,
)
from attempt_lab.eval.strength import PRIOR_FILENAME
from attempt_lab.models.longitudinal import HISTORY_FEATURES
from attempt_lab.models.monotonic import (
    ALL_MONOTONE_CONSTRAINTS,
    PARAMETERS,
    PROBABILITY_FLOOR,
    MonotonicAttemptModel,
    PartitionedMonotonicModel,
    build_federation_vocab,
    fit_attempt_model,
    fit_partitioned_attempt_model,
    load_monotonic_model,
)

MODEL_FILENAME = "attempt_v2_models.json"
EVALUATION_FILENAME = "attempt_v2_evaluation.json"
REFERENCE_CAPACITY_NAME = "300_trees_63_leaves"
V2_BOOSTING_ROUNDS = 300
V2_NUM_LEAVES = 63

JUMP_LOAD_FEATURES = (
    "jump_kg",
    "jump_pct",
    "weight_over_opener",
    "weight_over_typical_best",
)
EXTRA_CONTEXT_FEATURES = (
    "gap_days",
    "bodyweight_ratio",
    "BodyweightKg",
    "age_at_meet",
    "prior_meet_count",
    "days_since_prev_meet",
    "sex_code",
    "is_ipf_affiliate",
    "federation_code",
)
JUMP_BREAKS = [0.0, 0.025, 0.05, 0.10]
CURVE_CONTRAST_STEPS = 2


def attach_v2_context(
    attempts: pl.LazyFrame,
    contexts: pl.DataFrame,
    *,
    processed_dir: Path,
) -> pl.LazyFrame:
    """Attach Stage 1 priors, meet-day context, competition history, and pre-meet metadata."""
    base = attach_history_context(attempts, contexts)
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
    priors_meta = pl.scan_parquet(processed_dir / PRIOR_FILENAME).select(
        *ATTEMPT_KEYS, "gap_days", "bodyweight_ratio"
    )
    return (
        base.join(meets_meta, on="meet_entry_id", how="left", validate="m:1")
        .join(priors_meta, on=ATTEMPT_KEYS, how="left", validate="m:1")
        .with_columns(
            (pl.col("_parent_ipf") | (pl.col("Federation") == "IPF").fill_null(False))
            .cast(pl.Int8)
            .alias("is_ipf_affiliate")
        )
        .drop("_parent_ipf")
    )


def _score_subgroups(frame_by_split: dict[str, pl.DataFrame], model) -> dict:
    by_split = {}
    for split, rows in frame_by_split.items():
        probabilities = model.predict(rows)
        made = rows["made"].to_numpy()
        one_best = (rows["history_best_count"] == 1).to_numpy()
        history_groups = {"one_prior_best": one_best, "multiple_prior_bests": ~one_best}
        by_split[split] = {
            "by_slot": score_by_slot(rows, probabilities),
            "by_history": {
                name: score_probabilities(made[mask], probabilities[mask])
                for name, mask in history_groups.items()
                if mask.any()
            },
        }
    return by_split


def _load_response_diagnostics(frame_by_split: dict[str, pl.DataFrame], model) -> dict:
    """Measure 3rd-deadlift jump bias and +5 kg fixed-state drops for a calibrated model."""
    diagnostics = {}
    for split, rows in frame_by_split.items():
        dl3 = rows.filter(
            (pl.col("lift") == "deadlift")
            & (pl.col("attempt_num") == 3)
            & pl.col("jump_pct").is_finite()
            & (pl.col("jump_pct") > 0)
        )
        dl3_preds = model.predict(dl3)
        dl3_bins = (
            dl3.with_columns(
                pl.Series("pred", dl3_preds),
                pl.col("jump_pct").cut(JUMP_BREAKS).cast(pl.String).alias("jump_bin"),
            )
            .filter(pl.col("jump_bin").is_not_null())
            .group_by("jump_bin")
            .agg(
                pl.len().alias("attempts"),
                pl.col("made").mean().alias("make_rate"),
                pl.col("pred").mean().alias("mean_pred"),
                (pl.col("pred") - pl.col("made")).mean().alias("bias"),
            )
            .sort("jump_bin")
            .to_dicts()
        )

        candidates = load_candidates(rows)
        cand_preds = model.predict(candidates.drop("sweep_id"))
        drops = (
            candidates.with_columns(pl.Series("prob", cand_preds))
            .with_columns(
                (
                    pl.col("prob") - pl.col("prob").shift(-CURVE_CONTRAST_STEPS).over("sweep_id")
                ).alias("drop_5kg")
            )
            .filter(pl.col("drop_5kg").is_not_null())
            .group_by("lift", "attempt_num")
            .agg(
                pl.len().alias("load_pairs"),
                pl.col("drop_5kg").mean().alias("mean_drop"),
                pl.col("drop_5kg").quantile(0.9).alias("p90_drop"),
                (pl.col("drop_5kg") < -MONOTONICITY_TOLERANCE).sum().alias("increases"),
            )
            .sort("lift", "attempt_num")
            .to_dicts()
        )
        diagnostics[split] = {
            "third_deadlift_by_jump": dl3_bins,
            "fixed_state_5kg_drops": drops,
        }
    return diagnostics


def _evaluate_candidate(
    returning: pl.LazyFrame,
    frame_by_split: dict[str, pl.DataFrame],
    model: MonotonicAttemptModel | PartitionedMonotonicModel,
    *,
    train_attempts: int,
    val_attempts: int,
) -> tuple[dict, dict]:
    pooled_only = model.with_slot_calibration({})
    saved_pooled = pooled_only.to_dict()
    reloaded = load_monotonic_model(saved_pooled)
    probe = frame_by_split["val"].head(512).drop("made")
    if not np.array_equal(reloaded.predict(probe), pooled_only.predict(probe)):
        raise ValueError("Reloaded v2 model produces different predictions")

    raw = evaluate_attempts(returning, pooled_only.predict_raw)
    calibrated = evaluate_attempts(returning, pooled_only.predict)
    slot_calibrated = evaluate_attempts(returning, model.predict)
    assert_monotonic({"raw": raw, "calibrated": calibrated, "slot_calibrated": slot_calibrated})

    saved_full = model.to_dict()
    summary = {
        "training_attempts": train_attempts,
        "calibration_attempts": val_attempts,
        "calibration_knots": pooled_only.calibration.scores.size,
        "serialized_model_bytes": len(json.dumps(saved_full).encode("utf-8")),
        "serialized_pooled_bytes": len(json.dumps(saved_pooled).encode("utf-8")),
        "raw": raw,
        "calibrated": calibrated,
        "slot_calibrated": slot_calibrated,
        "calibrated_subgroups": _score_subgroups(frame_by_split, pooled_only),
        "slot_calibrated_subgroups": _score_subgroups(frame_by_split, model),
        "load_response": _load_response_diagnostics(frame_by_split, pooled_only),
        "slot_calibrated_load_response": _load_response_diagnostics(frame_by_split, model),
    }
    return summary, saved_full


def run_backtest(processed_dir: Path, output_dir: Path) -> dict:
    import lightgbm as lgb

    attempts, contexts, prior_policy, provenance = load_attempt_inputs(processed_dir)
    cap_report, cap_bundle = load_attempt_artifact(
        processed_dir,
        CAPACITY_REPORT,
        provenance=provenance,
        prior_policy=prior_policy,
        build_target="attempt-capacity",
    )
    if cap_bundle["prior_variant"] != PRIOR_VARIANT:
        raise ValueError("Capacity reference uses a different prior variant")

    print("Building enriched history-eligible v2 cohort ...", flush=True)
    returning = (
        attach_v2_context(attempts, contexts, processed_dir=processed_dir)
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
    print(f"Train federation vocab size: {len(federation_vocab)}", flush=True)

    base_context = tuple(MEET_DAY_FEATURES) + tuple(HISTORY_FEATURES)
    full_context = base_context + EXTRA_CONTEXT_FEATURES

    reference_model = MonotonicAttemptModel.from_dict(cap_bundle["models"][REFERENCE_CAPACITY_NAME])
    models: dict[str, dict] = {
        "reference": reference_model.to_dict(),
    }
    results: dict[str, dict] = {
        "reference": {
            **cap_report["models"][REFERENCE_CAPACITY_NAME],
            "load_response": _load_response_diagnostics(frame_by_split, reference_model),
        }
    }

    specs = (
        (
            "jump_constrained",
            lambda: fit_attempt_model(
                train_df,
                val_df,
                context_features=base_context,
                extra_load_features=JUMP_LOAD_FEATURES,
                boosting_rounds=V2_BOOSTING_ROUNDS,
                num_leaves=V2_NUM_LEAVES,
                fit_slot_cal=True,
            ),
        ),
        (
            "full_context",
            lambda: fit_attempt_model(
                train_df,
                val_df,
                context_features=full_context,
                extra_load_features=JUMP_LOAD_FEATURES,
                federation_vocab=federation_vocab,
                boosting_rounds=V2_BOOSTING_ROUNDS,
                num_leaves=V2_NUM_LEAVES,
                fit_slot_cal=True,
            ),
        ),
        (
            "per_slot_boosters",
            lambda: fit_partitioned_attempt_model(
                train_df,
                val_df,
                partition_keys=("attempt_num",),
                context_features=full_context,
                extra_load_features=JUMP_LOAD_FEATURES,
                federation_vocab=federation_vocab,
                boosting_rounds=V2_BOOSTING_ROUNDS,
                num_leaves=V2_NUM_LEAVES,
                fit_slot_cal=True,
            ),
        ),
        (
            "per_lift_slot_boosters",
            lambda: fit_partitioned_attempt_model(
                train_df,
                val_df,
                partition_keys=("lift", "attempt_num"),
                context_features=full_context,
                extra_load_features=JUMP_LOAD_FEATURES,
                federation_vocab=federation_vocab,
                boosting_rounds=V2_BOOSTING_ROUNDS,
                num_leaves=V2_NUM_LEAVES,
                fit_slot_cal=True,
            ),
        ),
    )

    for name, trainer in specs:
        print(f"Fitting and evaluating {name} ...", flush=True)
        fitted = trainer()
        summary, saved = _evaluate_candidate(
            returning,
            frame_by_split,
            fitted,
            train_attempts=train_df.height,
            val_attempts=val_df.height,
        )
        results[name] = summary
        models[name] = saved

    selection = {"split": "val", "metric": "raw_log_loss", "model": select_context_model(results)}
    metadata = {
        "provenance": provenance,
        "prior_policy": prior_policy,
        "prior_variant": PRIOR_VARIANT,
        "history_policy": cap_bundle["history_policy"],
        "source_artifact": cap_report["model_artifact"],
        "federation_vocab": list(federation_vocab),
        "selection": selection,
    }
    report = {
        **metadata,
        "model": "monotonic_lightgbm_v2_upgrades",
        "lightgbm_version": lgb.__version__,
        "tree_parameters": {
            **{k: v for k, v in PARAMETERS.items() if k != "monotone_constraints"},
            "num_leaves": V2_NUM_LEAVES,
            "boosting_rounds": V2_BOOSTING_ROUNDS,
        },
        "calibration": {"fit_split": "val", "method": "isotonic", "floor": PROBABILITY_FLOOR},
        "jump_load_features": {k: ALL_MONOTONE_CONSTRAINTS[k] for k in JUMP_LOAD_FEATURES},
        "extra_context_features": list(EXTRA_CONTEXT_FEATURES),
        "jump_breaks": JUMP_BREAKS,
        "curve_contrast_kg": CURVE_CONTRAST_STEPS * LOAD_STEP_KG,
        "coverage": cap_report["coverage"],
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

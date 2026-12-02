"""Backtest Stage 1 v2 heteroscedastic log-scale priors against Stage 1 v1."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from attempt_lab.config import ATTEMPTS_PARQUET, LIFTS, MEETS_PARQUET, PROCESSED_DIR, TRAIN_END_DATE
from attempt_lab.eval.attempt_backtest import write_attempt_artifacts
from attempt_lab.eval.cold_bodyweight import WEIGHT_PRIOR_FILENAME as COLD_BW_PRIOR_FILENAME
from attempt_lab.eval.strength import (
    PRIOR_FILENAME,
    REPORT_FILENAME,
    _reported_age_cohorts,
    score_normal,
)
from attempt_lab.models.cold_bodyweight import BODYWEIGHT_MEAN_COLUMN
from attempt_lab.models.strength_v2 import (
    LOG_SD_MAX,
    LOG_SD_MIN,
    MEAN_BOOSTING_ROUNDS,
    MEAN_PARAMETERS,
    N_FOLDS,
    STRENGTH_V2_FEATURES,
    VAR_BOOSTING_ROUNDS,
    VAR_PARAMETERS,
    build_strength_v2_features,
    fit_strength_v2_with_oof,
)

V2_PRIOR_FILENAME = "strength_priors_v2.parquet"
V2_MODEL_FILENAME = "strength_v2_model.json"
V2_REPORT_FILENAME = "strength_v2_evaluation.json"
PARQUET_EXPORT_COLUMNS = (
    "meet_entry_id",
    "lift",
    "v2_mean_kg",
    "v2_sd_kg",
    "v2_log_mean",
    "v2_log_sd",
    "career_pr_kg",
    "history_log_volatility",
    "last_meet_bombed_lift",
    "meets_last_365d",
    "prior_squat_best_kg",
    "prior_bench_best_kg",
    "prior_deadlift_best_kg",
    "prior_total_kg",
)


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _lognormal_nll(
    observed: NDArray[np.float64],
    log_mean: NDArray[np.float64],
    log_sd: NDArray[np.float64],
) -> float:
    z = (np.log(observed) - log_mean) / log_sd
    return float(
        np.mean(0.5 * np.log(2.0 * np.pi) + np.log(log_sd) + np.log(observed) + 0.5 * z**2)
    )


def _score_pair(frame: pl.DataFrame) -> dict:
    obs = frame.filter(pl.col("best_kg").is_finite() & (pl.col("best_kg") > 0))
    if obs.is_empty():
        return {"lift_rows": frame.height, "observed_bests": 0, "models": {}}

    best = obs["best_kg"].to_numpy()
    v1_mean = obs["anchor_mean_kg"].to_numpy()
    v1_sd = obs["v1_sd_kg"].to_numpy()
    v1_log_sd = np.clip(
        np.sqrt(np.log1p((v1_sd / np.maximum(v1_mean, 1.0)) ** 2)), LOG_SD_MIN, LOG_SD_MAX
    )
    v1_log_mean = np.log(np.maximum(v1_mean, 1.0)) - 0.5 * v1_log_sd**2

    v2_mean = obs["v2_mean_kg"].to_numpy()
    v2_sd = obs["v2_sd_kg"].to_numpy()
    v2_log_mean = obs["v2_log_mean"].to_numpy()
    v2_log_sd = obs["v2_log_sd"].to_numpy()

    return {
        "lift_rows": frame.height,
        "observed_bests": obs.height,
        "all_missed": frame.filter(pl.col("best_kg").is_null() & pl.col("took_attempt")).height,
        "no_attempt": frame.filter(~pl.col("took_attempt")).height,
        "models": {
            "v1": {
                **score_normal(best, v1_mean, v1_sd),
                "lognormal_nll": _lognormal_nll(best, v1_log_mean, v1_log_sd),
            },
            "v2": {
                **score_normal(best, v2_mean, v2_sd),
                "lognormal_nll": _lognormal_nll(best, v2_log_mean, v2_log_sd),
            },
        },
    }


def _score_strength_quartiles(returning: pl.DataFrame) -> list[dict]:
    """Score returning lifters by pre-meet last_best_kg quartile within each lift."""
    rows = returning.filter(
        pl.col("last_best_kg").is_finite()
        & (pl.col("last_best_kg") > 0)
        & pl.col("best_kg").is_finite()
        & (pl.col("best_kg") > 0)
    )
    if rows.is_empty():
        return []
    ranked = rows.with_columns(
        pl.col("last_best_kg")
        .rank(method="average")
        .over("lift")
        .truediv(pl.len().over("lift"))
        .alias("_pct")
    ).with_columns(
        pl.when(pl.col("_pct") <= 0.25)
        .then(pl.lit("Q1 (lightest 25%)"))
        .when(pl.col("_pct") <= 0.50)
        .then(pl.lit("Q2"))
        .when(pl.col("_pct") <= 0.75)
        .then(pl.lit("Q3"))
        .otherwise(pl.lit("Q4 (strongest 25%)"))
        .alias("quartile")
    )
    order = ["Q1 (lightest 25%)", "Q2", "Q3", "Q4 (strongest 25%)"]
    return [
        {"quartile": q, **_score_pair(ranked.filter(pl.col("quartile") == q))} for q in order
    ]


def _score_split(frame: pl.DataFrame) -> dict:
    cold_start = pl.col("gap_days").is_null()
    returning = frame.filter(~cold_start)
    return {
        "overall": _score_pair(frame),
        "by_lift": {lift: _score_pair(frame.filter(pl.col("lift") == lift)) for lift in LIFTS},
        "by_history": {
            "no_prior_best": _score_pair(frame.filter(cold_start)),
            "return_within_year": _score_pair(frame.filter(pl.col("gap_days") <= 365)),
            "return_after_year": _score_pair(frame.filter(pl.col("gap_days") > 365)),
        },
        "cold_start_by_age": {
            name: _score_pair(frame.filter(cold_start & cond))
            for name, cond in _reported_age_cohorts().items()
        },
        "returning_by_strength_quartile": _score_strength_quartiles(returning),
    }


def run_backtest(processed_dir: Path, output_dir: Path) -> dict:
    import lightgbm as lgb

    meets_path = processed_dir / MEETS_PARQUET.name
    attempts_path = processed_dir / ATTEMPTS_PARQUET.name
    v1_priors_path = processed_dir / PRIOR_FILENAME
    cold_bw_path = processed_dir / COLD_BW_PRIOR_FILENAME
    strength_report = json.loads((processed_dir / REPORT_FILENAME).read_text(encoding="utf-8"))

    meets_hash = _sha256(meets_path)
    if meets_hash != strength_report["meets_parquet_sha256"]:
        raise ValueError("Strength priors are from a different meet snapshot. Run `make strength`.")

    v1_priors = pl.read_parquet(v1_priors_path)
    provenance = {
        "meets_parquet_sha256": meets_hash,
        "attempts_parquet_sha256": _sha256(attempts_path),
        "strength_priors_parquet_sha256": _sha256(v1_priors_path),
    }
    if cold_bw_path.exists():
        cold_bw = pl.read_parquet(cold_bw_path)
        v1_priors = v1_priors.join(
            cold_bw.select("meet_entry_id", "lift", BODYWEIGHT_MEAN_COLUMN),
            on=["meet_entry_id", "lift"],
            how="left",
            validate="1:1",
        )
        provenance["cold_start_bodyweight_priors_sha256"] = _sha256(cold_bw_path)

    prior_policy = {
        "bodyweight_by_direction": strength_report["bodyweight"]["selection"]["by_direction"],
        "cold_start_model": strength_report["cold_start_age"]["selection"]["model"],
    }

    print("Building Stage 1 v2 strictly causal feature table ...", flush=True)
    features = build_strength_v2_features(
        pl.scan_parquet(meets_path),
        pl.scan_parquet(attempts_path),
        v1_priors,
        policy=prior_policy,
    )

    print("Fitting 5-fold lifter-grouped OOF Stage 1 v2 distributional model ...", flush=True)
    model, combined = fit_strength_v2_with_oof(features)

    # Atomic parquet write + JSON model/report artifacts
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_tmp = output_dir / f".{V2_PRIOR_FILENAME}.part"
    combined.select(*PARQUET_EXPORT_COLUMNS).write_parquet(parquet_tmp, compression="zstd")
    parquet_tmp.replace(output_dir / V2_PRIOR_FILENAME)
    provenance["strength_priors_v2_parquet_sha256"] = _sha256(output_dir / V2_PRIOR_FILENAME)

    splits = {
        split: _score_split(combined.filter(pl.col("split") == split)) for split in ("val", "test")
    }

    bundle = {
        "provenance": provenance,
        "prior_policy": prior_policy,
        "model": model.to_dict(),
    }
    report = {
        "model": "stage1_v2_heteroscedastic_lognormal",
        "lightgbm_version": lgb.__version__,
        "provenance": provenance,
        "prior_policy": prior_policy,
        "training_end": TRAIN_END_DATE,
        "n_folds": N_FOLDS,
        "scale_tau": model.scale_tau,
        "federation_vocab_size": len(model.federation_vocab),
        "features": list(STRENGTH_V2_FEATURES),
        "mean_parameters": {**MEAN_PARAMETERS, "boosting_rounds": MEAN_BOOSTING_ROUNDS},
        "var_parameters": {**VAR_PARAMETERS, "boosting_rounds": VAR_BOOSTING_ROUNDS},
        "splits": splits,
    }
    write_attempt_artifacts(
        output_dir,
        bundle=bundle,
        model_filename=V2_MODEL_FILENAME,
        report=report,
        report_filename=V2_REPORT_FILENAME,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output_dir = args.output_dir or args.processed_dir
    run_backtest(args.processed_dir, output_dir)
    print(
        f"Wrote {V2_PRIOR_FILENAME}, {V2_MODEL_FILENAME}, and {V2_REPORT_FILENAME} in {output_dir}"
    )


if __name__ == "__main__":
    main()

"""Score the frozen attempt models on meet dates beyond the registered benchmark."""

import argparse
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from attempt_lab.config import ATTEMPTS_PARQUET, DOCS_DIR, MEETS_PARQUET, ROOT_DIR
from attempt_lab.data.etl import CSV_SCHEMA_OVERRIDES, transform_raw_frame
from attempt_lab.eval.attempt_backtest import _sha256
from attempt_lab.eval.attempt_effort import CHALLENGER as REFERENCE
from attempt_lab.eval.attempt_effort import MODEL_FILENAME as REFERENCE_FILENAME
from attempt_lab.eval.attempt_reliability import SMALL_DL3_JUMP, _summarize_small_jumps
from attempt_lab.eval.attempts import (
    eligible_attempts,
    load_candidates,
    score_load_sweep,
    score_probabilities,
)
from attempt_lab.eval.model_alternatives import attach_readiness_context
from attempt_lab.eval.strength import PRIOR_FILENAME
from attempt_lab.eval.strength_v2 import (
    PARQUET_EXPORT_COLUMNS,
    V2_MODEL_FILENAME,
    V2_PRIOR_FILENAME,
)
from attempt_lab.models.cold_bodyweight import add_cold_start_bodyweight_prior
from attempt_lab.models.cold_start import add_cold_start_age_prior
from attempt_lab.models.monotonic import MonotonicAttemptModel
from attempt_lab.models.strength import add_lift_history, add_strength_priors, lift_outcomes
from attempt_lab.models.strength_v2 import (
    StrengthV2Model,
    build_strength_v2_features,
    lognormal_to_kg_moments,
)

REGISTRATION = DOCS_DIR / "log" / "07-fresh-attempt-holdout.json"
ARCHIVE = ROOT_DIR / ".local" / "fresh-holdout"
WEIGHTED_FILENAME = "training_small_jump_models.json"
BLEND_FILENAME = "training_blend_models.json"


def _scan_csv(path: Path) -> pl.LazyFrame:
    return pl.scan_csv(path, schema_overrides=CSV_SCHEMA_OVERRIDES, null_values=[""])


def _append_raw_rows(history: Path, update: Path, cutoff: date) -> pl.DataFrame | None:
    latest = _scan_csv(update).filter(pl.col("Date") > cutoff.isoformat()).collect()
    if latest.is_empty():
        return None
    archived = _scan_csv(history).filter(pl.col("Date") <= cutoff.isoformat()).collect()
    return pl.concat([archived, latest.select(archived.columns)])


def _write_inference_priors(directory: Path, cutoff: date, strength: dict) -> None:
    meets = pl.scan_parquet(directory / MEETS_PARQUET.name)
    attempts = pl.scan_parquet(directory / ATTEMPTS_PARQUET.name)
    outcomes = lift_outcomes(meets).collect()
    v1 = add_cold_start_bodyweight_prior(
        add_cold_start_age_prior(add_strength_priors(add_lift_history(outcomes)))
    )
    context_columns = ("meet_entry_id", "lift", "gap_days", "prior_mean_kg", "bodyweight_ratio")
    v1.select(*context_columns).write_parquet(directory / PRIOR_FILENAME)
    features = build_strength_v2_features(
        meets, attempts, v1, policy=strength["prior_policy"]
    ).filter(pl.col("Date") > cutoff)
    model = StrengthV2Model.from_dict(strength["model"])
    log_mean, log_sd = model.predict_log_params(features)
    mean, sd = lognormal_to_kg_moments(log_mean, log_sd)
    features.with_columns(
        pl.Series("v2_mean_kg", mean),
        pl.Series("v2_sd_kg", sd),
        pl.Series("v2_log_mean", log_mean),
        pl.Series("v2_log_sd", log_sd),
    ).select(*PARQUET_EXPORT_COLUMNS).write_parquet(directory / V2_PRIOR_FILENAME)


def _score_comparison(rows: pl.DataFrame, artifacts: dict) -> dict:
    reference = artifacts[REFERENCE_FILENAME]["models"][REFERENCE]
    weighted = artifacts[WEIGHTED_FILENAME]["models"]["challenger"]
    blend = artifacts[BLEND_FILENAME]
    models = {
        name: MonotonicAttemptModel.from_dict(saved).with_slot_calibration({})
        for name, saved in {
            "reference": reference,
            "small_jump_weighted": weighted,
            "readiness_blend": blend["models"]["challenger"],
        }.items()
    }

    def predict(frame: pl.DataFrame) -> dict:
        members = {
            name: model.predict(frame) if frame.height else np.empty(0)
            for name, model in models.items()
        }
        members["readiness_blend"] = (
            blend["settings"]["reference_fraction"] * members["reference"]
            + blend["settings"]["readiness_fraction"] * members["readiness_blend"]
        )
        return members

    grid = load_candidates(rows)
    swept = predict(grid)
    small = rows.select(SMALL_DL3_JUMP.fill_null(False)).to_series()
    small_rows = rows.select("made", "prev_made").filter(small)
    outcomes = rows["made"].to_numpy()
    results = {
        name: {
            "overall": score_probabilities(outcomes, probabilities),
            "small_jump": _summarize_small_jumps(small_rows, probabilities[small.to_numpy()]),
            "load_sweep": score_load_sweep(grid, swept[name]),
        }
        for name, probabilities in predict(rows).items()
    }
    baseline = results["reference"]
    deltas = {
        name: {
            "overall_log_loss": scores["overall"]["log_loss"] - baseline["overall"]["log_loss"],
            "small_jump": {
                cohort: {
                    metric: stats[metric] - baseline["small_jump"][cohort][metric]
                    for metric in ("log_loss", "signed_bias")
                }
                for cohort, stats in scores["small_jump"].items()
            },
        }
        for name, scores in results.items()
        if name != "reference"
    }
    return {
        "metrics": results,
        "challenger_minus_reference": deltas,
        "monotonicity_passed": all(
            scores["load_sweep"]["increasing_pairs"] == 0 for scores in results.values()
        ),
    }


def run_holdout(fresh_csv: Path, *, archive: Path = ARCHIVE) -> dict:
    import lightgbm as lgb

    registration = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    cutoff = date.fromisoformat(registration["last_benchmark_meet_date"])
    historical = registration["historical_snapshot"]
    history_path = archive / historical["filename"]
    artifacts = {}
    checksums = {**registration["artifacts"], history_path.name: historical["sha256"]}
    for name, digest in checksums.items():
        path = archive / name
        if _sha256(path) != digest:
            raise ValueError(f"Frozen input checksum differs for {path}")
        if path.suffix == ".json":
            artifacts[name] = json.loads(path.read_text(encoding="utf-8"))
    if any(
        artifacts[name]["lightgbm_version"] != lgb.__version__
        for name in (WEIGHTED_FILENAME, BLEND_FILENAME)
    ):
        raise ValueError("Use the frozen attempt bundles' LightGBM version")

    digest = _sha256(fresh_csv)
    report = {
        "registration": registration,
        "fresh_csv": {"filename": fresh_csv.name, "sha256": digest},
        "fresh_meet_entries": 0,
        "eligible_attempts": 0,
        "status": "no_fresh_meets",
    }
    if digest == historical["sha256"]:
        return report
    source = _append_raw_rows(history_path, fresh_csv, cutoff)
    if source is None:
        return report

    meets, attempts, _ = transform_raw_frame(source)
    del source
    fresh_dates = meets.filter(pl.col("Date") > cutoff)["Date"]
    if fresh_dates.is_empty():
        return report
    report.update(
        fresh_meet_entries=len(fresh_dates),
        meet_date_range=[fresh_dates.min().isoformat(), fresh_dates.max().isoformat()],
        status="no_history_eligible_attempts",
    )

    with TemporaryDirectory() as scratch:
        directory = Path(scratch)
        meets.write_parquet(directory / MEETS_PARQUET.name)
        attempts.write_parquet(directory / ATTEMPTS_PARQUET.name)
        del meets, attempts
        _write_inference_priors(directory, cutoff, artifacts[V2_MODEL_FILENAME])
        rows = (
            eligible_attempts(
                attach_readiness_context(
                    pl.scan_parquet(directory / ATTEMPTS_PARQUET.name), processed_dir=directory
                )
            )
            .filter(pl.col("Date") > cutoff)
            .collect()
        )
    if rows.is_empty():
        return report
    return dict(
        report,
        status="scored",
        eligible_attempts=rows.height,
        **_score_comparison(rows, artifacts),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-csv", required=True, type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_holdout(args.fresh_csv, archive=args.archive)
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
        print(f"{report['status']}: wrote {args.output}")
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()

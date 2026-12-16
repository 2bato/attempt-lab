"""Replay a held-out meet with the frozen strength and attempt models."""

import argparse
import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import ndtri

from attempt_lab.config import LIFTS, MEETS_PARQUET, PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import _sha256, load_attempt_artifact, load_attempt_inputs
from attempt_lab.eval.attempt_effort import CHALLENGER as REFERENCE
from attempt_lab.eval.attempt_effort import EVALUATION_FILENAME as SOURCE_REPORT
from attempt_lab.eval.attempt_history import COMPLETED_LIFT_FEATURES
from attempt_lab.eval.attempt_stage1_v2 import attach_s1v2_context
from attempt_lab.eval.attempts import (
    LOAD_STEP_KG,
    MONOTONICITY_TOLERANCE,
    SWEEP_HALF_WIDTH_STEPS,
    eligible_attempts,
)
from attempt_lab.eval.longitudinal import HAS_HISTORY
from attempt_lab.eval.strength import PRIOR_FILENAME
from attempt_lab.eval.strength_v2 import V2_PRIOR_FILENAME
from attempt_lab.models.monotonic import MonotonicAttemptModel
from attempt_lab.planning.correction import (
    SparseMonotoneScorer,
    load_smooth_blend_scorer,
    predict_anchored_smooth,
)
from attempt_lab.planning.loads import BAR_AND_COLLARS_KG, record_loads, standard_loads


def _candidate_weights(weight: float, previous: float | None, made: int | None) -> list[float]:
    center = weight / LOAD_STEP_KG
    low = (
        BAR_AND_COLLARS_KG
        if previous is not None and made is not None
        else (math.floor(center) - SWEEP_HALF_WIDTH_STEPS) * LOAD_STEP_KG
    )
    high = (math.ceil(center) + SWEEP_HALF_WIDTH_STEPS) * LOAD_STEP_KG
    return list(standard_loads(low, high, previous if made is not None else None, bool(made)))


def _replay_lift(
    states: pl.DataFrame,
    model: MonotonicAttemptModel,
    prior: dict,
    last_best: float,
    applicable_record: float | None,
    scorer: SparseMonotoneScorer | None = None,
) -> dict:
    attempts = []
    best = None
    for row in states.sort("attempt_num").iter_slices(n_rows=1):
        state = row.row(0, named=True)
        weight, made, slot = state["weight_kg"], state["made"], state["attempt_num"]
        previous, previous_made = state["prev_weight_kg"], state["prev_made"]
        standard = _candidate_weights(weight, previous, previous_made)
        chips = (
            []
            if applicable_record is None
            else _record_weights(
                max(standard, default=weight), applicable_record, previous, previous_made
            )
        )
        candidates = sorted(standard + chips)
        all_weights = sorted(set(candidates) | {weight})
        if scorer is not None:
            probabilities = predict_anchored_smooth(row, all_weights, scorer)
        else:
            grid = row.drop("weight_kg", "made").join(
                pl.DataFrame({"weight_kg": all_weights}), how="cross"
            )
            probabilities = model.predict(grid)
        if np.any(np.diff(probabilities) > MONOTONICITY_TOLERANCE):
            raise ValueError(f"Make probability increased in {state['lift']} attempt {slot}")
        seen = {load: float(p) for load, p in zip(all_weights, probabilities, strict=True)}
        actual = seen[weight]
        record = {
            "attempt_num": slot,
            "chosen_kg": weight,
            "chosen_probability": actual,
            "made": bool(made),
            "best_before_kg": best,
            "candidates": [
                {"weight_kg": load, "make_probability": seen[load], "record_chip": load in chips}
                for load in candidates
            ],
        }
        if slot == 1:
            # Declared openers can be compared before any lifting. Bench and
            # deadlift get updated scores when the preceding lifts are complete.
            before_row = row.with_columns(
                pl.lit(None, dtype=row.schema[column]).alias(column)
                for column in COMPLETED_LIFT_FEATURES
            )
            if scorer is not None:
                pre_meet = predict_anchored_smooth(before_row, all_weights, scorer)
            else:
                before = before_row.drop("weight_kg", "made").join(
                    pl.DataFrame({"weight_kg": all_weights}), how="cross"
                )
                pre_meet = model.predict(before)
            if np.any(np.diff(pre_meet) > MONOTONICITY_TOLERANCE):
                raise ValueError(f"Make probability increased for the pre-meet {state['lift']}")
            before_by_load = dict(zip(all_weights, pre_meet.tolist(), strict=True))
            record["chosen_probability_pre_meet"] = before_by_load[weight]
            record["pre_meet_candidates"] = [
                {
                    "weight_kg": load,
                    "make_probability": before_by_load[load],
                    "record_chip": load in chips,
                }
                for load in candidates
            ]
        if slot == 3 and best is not None:
            for candidate in record["candidates"]:
                candidate["expected_added_kg"] = (candidate["weight_kg"] - best) * candidate[
                    "make_probability"
                ]
        attempts.append(record)
        if made:
            best = max(best or 0, weight)
            if applicable_record is not None:
                applicable_record = max(applicable_record, weight)
    log_mean, log_sd = prior["v2_log_mean"], prior["v2_log_sd"]
    return {
        "lift": prior["lift"],
        "latest_prior_best_kg": last_best,
        "forecast_best_mean_kg": prior["v2_mean_kg"],
        "forecast_best_80_pct_kg": [
            float(value) for value in np.exp(log_mean + log_sd * ndtri([0.1, 0.9]))
        ],
        "recorded_best_kg": best,
        "attempts": attempts,
    }


def _record_weights(
    high: float, record: float, previous: float | None, made: int | None
) -> list[float]:
    return [
        load
        for load in record_loads(BAR_AND_COLLARS_KG, high, previous, bool(made), record)
        if load % LOAD_STEP_KG
    ]


def load_reference(processed_dir: Path) -> tuple[pl.LazyFrame, dict, dict, MonotonicAttemptModel]:
    """Load attempt data and the selected, pooled-calibrated benchmark model."""
    import lightgbm as lgb

    attempts, _, policy, provenance = load_attempt_inputs(processed_dir)
    v2_path = processed_dir / V2_PRIOR_FILENAME
    provenance["strength_priors_v2_parquet_sha256"] = _sha256(v2_path)
    report, bundle = load_attempt_artifact(
        processed_dir,
        SOURCE_REPORT,
        provenance=provenance,
        prior_policy=policy,
        build_target="attempt-effort",
    )
    if report["lightgbm_version"] != lgb.__version__:
        raise ValueError("Use the frozen reference bundle's LightGBM version")
    model = MonotonicAttemptModel.from_dict(bundle["models"][REFERENCE]).with_slot_calibration({})
    artifact = {"member": REFERENCE, "calibration": "pooled", **report["model_artifact"]}
    return attempts, artifact, provenance, model


def load_case(
    name: str, processed_dir: Path, meet_date: date | None
) -> tuple[dict, pl.DataFrame, MonotonicAttemptModel]:
    """Reconstruct observed decision states against the frozen benchmark."""
    attempts, artifact, provenance, model = load_reference(processed_dir)

    matches = pl.scan_parquet(processed_dir / MEETS_PARQUET.name).filter(pl.col("Name") == name)
    meet_entries = matches.collect()
    selected_date = meet_date or meet_entries["Date"].max()
    selected = meet_entries.filter(pl.col("Date") == selected_date)
    if selected.height != 1:
        raise ValueError(f"Expected one canonical meet entry for {name} on {selected_date}")
    meet = selected.row(0, named=True)
    if meet["split"] != "test":
        raise ValueError("A chronological replay requires a meet after the 2024 calibration period")
    meet_id = meet["meet_entry_id"]
    lifter_history = attempts.filter(pl.col("Name") == name, pl.col("Date") <= selected_date)
    contextual = attach_s1v2_context(lifter_history, processed_dir=processed_dir)
    states = eligible_attempts(
        contextual.filter(HAS_HISTORY, pl.col("meet_entry_id") == meet_id)
    ).collect()
    metadata = {
        "meet": {
            "name": name,
            "competition": meet["MeetName"],
            "federation": meet["Federation"],
            "date": selected_date.isoformat(),
            "entry_id": meet_id,
            "weigh_in_kg": meet["BodyweightKg"],
            "recorded_total_kg": meet["TotalKg"],
            "earlier_meets": meet_entries.filter(pl.col("Date") < selected_date).height,
        },
        "model": artifact,
        "provenance": provenance,
    }
    return metadata, states, model


def replay_meet(
    name: str,
    *,
    processed_dir: Path,
    meet_date: date | None = None,
    applicable_records: dict[str, float] | None = None,
    smooth: bool = False,
) -> dict:
    records = applicable_records or {}
    metadata, states, model = load_case(name, processed_dir, meet_date)
    scorer = load_smooth_blend_scorer(processed_dir, model) if smooth else None
    if smooth:
        metadata["model"] = {**metadata["model"], "smoothing": "smooth_blend_pchip_0.02"}
    meet_id = metadata["meet"]["entry_id"]
    prior = pl.read_parquet(processed_dir / V2_PRIOR_FILENAME).filter(
        pl.col("meet_entry_id") == meet_id
    )
    previous = pl.read_parquet(processed_dir / PRIOR_FILENAME).filter(
        pl.col("meet_entry_id") == meet_id
    )
    return {
        **metadata,
        "applicable_records_kg": records,
        "lifts": [
            _replay_lift(
                states.filter(pl.col("lift") == lift),
                model,
                prior.filter(pl.col("lift") == lift).row(0, named=True),
                previous.filter(pl.col("lift") == lift)["prior_mean_kg"].item(),
                records.get(lift),
                scorer,
            )
            for lift in LIFTS
            if lift in states["lift"]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--date", type=date.fromisoformat)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--smooth", action="store_true", help="Apply smooth_blend + PCHIP chip smoothing"
    )
    parser.add_argument(
        "--record",
        action="append",
        default=[],
        nargs=2,
        metavar=("LIFT", "KG"),
        help="Include off-grid loads for a verified record the lifter can attempt",
    )
    args = parser.parse_args()
    records = {}
    for lift, value in args.record:
        try:
            record = float(value)
        except ValueError:
            parser.error("Record weight must be numeric")
        if lift not in LIFTS or lift in records or not math.isfinite(record) or record <= 0:
            parser.error("Supply at most one finite, positive eligible record per lift")
        records[lift] = record
    replay = replay_meet(
        args.name,
        processed_dir=args.processed_dir,
        meet_date=args.date,
        applicable_records=records,
        smooth=args.smooth,
    )
    output = json.dumps(replay, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()

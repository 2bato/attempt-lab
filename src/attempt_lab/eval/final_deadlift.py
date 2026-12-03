"""Retroactively score final-round placement choices under the recorded rival calls."""

import argparse
import json
from datetime import date
from pathlib import Path

import polars as pl

from attempt_lab.analysis.meet_case_study import load_reference
from attempt_lab.config import MEETS_PARQUET, PROCESSED_DIR
from attempt_lab.eval.attempt_stage1_v2 import attach_s1v2_context
from attempt_lab.eval.attempts import eligible_attempts
from attempt_lab.eval.longitudinal import HAS_HISTORY
from attempt_lab.planning.placement import FinalCall, Standing, placement_probability

DIVISION_KEYS = (
    "Date",
    "Federation",
    "MeetName",
    "MeetCountry",
    "MeetState",
    "MeetTown",
    "Sex",
    "Equipment",
    "Event",
    "Division",
    "WeightClassKg",
)


def _total(subtotal: float, deadlift: float) -> float:
    return subtotal + deadlift if subtotal and deadlift else 0.0


def _final_call(entry: dict, weight: float | None, probability: float) -> FinalCall:
    squat, bench = entry["Best3SquatKg"], entry["Best3BenchKg"]
    subtotal = squat + bench if squat and bench and min(squat, bench) > 0 else 0.0
    banked = max(0.0, entry["Deadlift1Kg"] or 0.0, entry["Deadlift2Kg"] or 0.0)
    bodyweight = entry["BodyweightKg"]
    if not bodyweight or bodyweight <= 0:
        raise ValueError(f"Missing weigh-in for {entry['Name']}")
    return FinalCall(
        weight,
        probability,
        Standing(_total(subtotal, max(banked, weight or 0)), bodyweight),
        Standing(_total(subtotal, banked), bodyweight),
    )


def run_replay(case: dict, processed_dir: Path, top: int) -> dict:
    attempts, artifact, provenance, model = load_reference(processed_dir)
    if case["model"] != artifact or case["provenance"] != provenance:
        raise ValueError("The case replay and the placement model have different frozen inputs")
    entry_id = case["meet"]["entry_id"]
    meet_date = date.fromisoformat(case["meet"]["date"])
    meets = pl.scan_parquet(processed_dir / MEETS_PARQUET.name)
    focus = meets.filter(pl.col("meet_entry_id") == entry_id).collect().row(0, named=True)
    if focus["Place"] == "G":
        raise ValueError("A guest entry is ineligible for placement")
    division = meets.filter(
        *(pl.col(key).eq_missing(focus[key]) for key in DIVISION_KEYS),
        pl.col("Place").ne_missing(pl.lit("G")),
    ).collect()
    source = attempts.filter(
        pl.col("Name").is_in(division["Name"].to_list()), pl.col("Date") <= meet_date
    )
    third = eligible_attempts(
        attach_s1v2_context(source, processed_dir=processed_dir).filter(
            HAS_HISTORY,
            pl.col("Date") == meet_date,
            pl.col("lift") == "deadlift",
            pl.col("attempt_num") == 3,
            pl.col("meet_entry_id").is_in(division["meet_entry_id"].to_list()),
        )
    ).collect()
    scores = (
        dict(zip(third["meet_entry_id"], model.predict(third.drop("made")), strict=True))
        if third.height
        else {}
    )

    unresolved = []
    rivals_if_unknown_miss = []
    rivals_if_unknown_make = []
    for entry in division.iter_rows(named=True):
        if entry["meet_entry_id"] == entry_id:
            continue
        weight = abs(entry["Deadlift3Kg"] or 0) or None
        p = scores.get(entry["meet_entry_id"]) if weight else 0.0
        if p is None:
            unresolved.append(entry["Name"])
        rivals_if_unknown_miss.append(_final_call(entry, weight, float(p) if p is not None else 0))
        rivals_if_unknown_make.append(_final_call(entry, weight, float(p) if p is not None else 1))

    last = next(lift for lift in case["lifts"] if lift["lift"] == "deadlift")["attempts"][2]

    def evaluate(weight: float, probability: float) -> dict:
        call = _final_call(focus, weight, probability)
        return {
            "weight_kg": call.weight_kg,
            "make_probability": call.probability,
            "total_if_made_kg": call.made.total_kg,
            "total_if_missed_kg": call.missed.total_kg,
            "expected_total_kg": call.expected_total(),
            "placement_probability_min": placement_probability(call, rivals_if_unknown_make, top),
            "placement_probability_max": placement_probability(call, rivals_if_unknown_miss, top),
        }

    candidates = [evaluate(row["weight_kg"], row["make_probability"]) for row in last["candidates"]]
    return {
        "meet": case["meet"],
        "model": artifact,
        "target_placing": top,
        "division_size": division.height,
        "unscored_rivals": unresolved,
        "called": evaluate(last["chosen_kg"], last["chosen_probability"]),
        "best_by_expected_total": max(candidates, key=lambda row: row["expected_total_kg"]),
        "best_by_placement": max(
            candidates,
            key=lambda row: (
                row["placement_probability_min"],
                row["placement_probability_max"],
                row["expected_total_kg"],
            ),
        ),
        "candidates": candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    case = json.loads(args.case.read_text(encoding="utf-8"))
    report = run_replay(case, args.processed_dir, args.top)
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()

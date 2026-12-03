"""Compare exact conditional lift plans with the observed decisions in a meet replay."""

import argparse
import json
from dataclasses import asdict
from datetime import date
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from attempt_lab.analysis.meet_case_study import load_case
from attempt_lab.config import PROCESSED_DIR
from attempt_lab.models.monotonic import MonotonicAttemptModel
from attempt_lab.planning.lift import (
    Attempt,
    Decision,
    History,
    LoadMenu,
    Objective,
    build_lift_tree,
)
from attempt_lab.planning.lightgbm import score_lift_decisions
from attempt_lab.planning.loads import BAR_AND_COLLARS_KG, RecordEligibility, RecordRule

BOMBOUT_PENALTIES_KG = (0.0, 250.0, 1_000.0, 4_000.0)
MENU_MINIMUM_PRIOR_FRACTION = 0.85
MENU_MAXIMUM_PRIOR_SD = 2.0


def prior_load_menu(context: pl.DataFrame, record: RecordRule) -> LoadMenu:
    mean = context["strength_mean_kg"].item()
    sd = context["strength_sd_kg"].item()
    return LoadMenu(
        max(BAR_AND_COLLARS_KG, MENU_MINIMUM_PRIOR_FRACTION * mean),
        mean + MENU_MAXIMUM_PRIOR_SD * sd,
        record,
    )


def _replay_lift(
    lift: dict,
    context: pl.DataFrame,
    model: MonotonicAttemptModel,
    record: RecordRule,
    banked_kg: float,
    target: float | None,
) -> dict:
    menu = prior_load_menu(context, record)
    scorer = partial(score_lift_decisions, model, context)
    start = perf_counter()
    tree = build_lift_tree(menu, scorer)
    build_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    frontier = [
        {"bombout_penalty_kg": penalty, **asdict(tree.solve(Objective(banked_kg, penalty)).chosen)}
        for penalty in BOMBOUT_PENALTIES_KG
    ]
    solve_ms = (perf_counter() - start) * 1000 / len(frontier)
    decisions = []
    history: History = ()
    for slot, observed in enumerate(lift["attempts"], start=1):
        if observed["attempt_num"] != slot:
            raise ValueError("The observed replay requires contiguous attempt slots")
        if history not in tree.probabilities:
            tree = build_lift_tree(menu, scorer, history=history)
        actual_kg = observed["chosen_kg"]
        plan = tree.solve(Objective(banked_kg), history)
        actual = next(
            (action for action in plan.alternatives if action.weight_kg == actual_kg), None
        )
        probability = scorer([Decision(history, actual_kg)])[0]
        if not np.isclose(probability, observed["chosen_probability"], rtol=0, atol=1e-12):
            raise ValueError("Hypothetical-state features fail to reproduce the observed forecast")
        decisions.append(
            {
                "attempt_num": slot,
                "called_kg": actual_kg,
                "called_make_probability": float(probability),
                "made": observed["made"],
                "expected_total_choice": asdict(plan.chosen),
                "called_with_optimal_continuation": None if actual is None else asdict(actual),
                "target_choice": None
                if target is None
                else asdict(
                    tree.solve(Objective(banked_kg, target_total_kg=target), history).chosen
                ),
            }
        )
        history = (*history, Attempt(actual_kg, observed["made"]))
    opener_kg = lift["attempts"][0]["chosen_kg"]
    range_kg = (menu.low_kg, menu.high_kg)
    locked = None
    if menu.low_kg <= opener_kg <= menu.high_kg:
        locked_menu = LoadMenu(*range_kg, record, ((opener_kg, opener_kg), range_kg, range_kg))
        locked_tree = build_lift_tree(locked_menu, scorer)
        locked = {
            "expected_total": asdict(locked_tree.solve(Objective(banked_kg)).chosen),
            "target": None
            if target is None
            else asdict(locked_tree.solve(Objective(banked_kg, target_total_kg=target)).chosen),
        }
    return {
        "lift": lift["lift"],
        "load_window_kg": [menu.low_kg, menu.high_kg],
        "record_eligibility": record.eligibility,
        "banked_other_lifts_kg": banked_kg,
        "target_total_kg": target,
        "initial_penalty_sweep": frontier,
        "with_observed_opener_locked": locked,
        "decisions": decisions,
        "timing_ms": {"initial_tree_and_scoring": build_ms, "mean_initial_solve": solve_ms},
    }


def run_replay(case: dict, processed_dir: Path, target: float | None = None) -> dict:
    meet = case["meet"]
    metadata, states, model = load_case(
        meet["name"], processed_dir, date.fromisoformat(meet["date"])
    )
    if any(metadata[key] != case[key] for key in ("meet", "model", "provenance")):
        raise ValueError("The case replay and the live planner have different frozen inputs")
    banked = 0.0
    lifts = []
    for lift in case["lifts"]:
        name = lift["lift"]
        record_kg = case["applicable_records_kg"].get(name)
        record = RecordRule(RecordEligibility.ELIGIBLE, record_kg) if record_kg else RecordRule()
        opener = states.filter(pl.col("lift") == name, pl.col("attempt_num") == 1)
        subtotal = _replay_lift(
            lift, opener, model, record, banked, target if name == "deadlift" else None
        )
        lifts.append(subtotal)
        if lift["recorded_best_kg"] is None:
            break
        banked += lift["recorded_best_kg"]
    return {**metadata, "lifts": lifts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--target-total", type=float, help="Target to reach on deadlift")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    case = json.loads(args.case.read_text(encoding="utf-8"))
    result = run_replay(case, args.processed_dir, args.target_total)
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()

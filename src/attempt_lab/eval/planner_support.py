"""Compare planner policies with and without historical weight-choice checks."""

import argparse
import json
from dataclasses import asdict
from datetime import date
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from attempt_lab.analysis.meet_case_study import load_case, load_reference
from attempt_lab.config import PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import load_attempt_artifact
from attempt_lab.eval.attempt_effort import EVALUATION_FILENAME as REFERENCE_REPORT
from attempt_lab.eval.attempt_stage1_v2 import attach_s1v2_context
from attempt_lab.eval.attempts import eligible_attempts
from attempt_lab.eval.longitudinal import HAS_HISTORY
from attempt_lab.eval.model_alternatives import EVALUATION_FILENAME as CHOICE_REPORT
from attempt_lab.eval.model_alternatives import LOW_CHOICE_PROBABILITY
from attempt_lab.eval.planner import prior_load_menu
from attempt_lab.models.monotonic import MonotonicAttemptModel
from attempt_lab.models.weight_choice import WeightChoiceModel
from attempt_lab.planning.lift import (
    Attempt,
    Decision,
    History,
    LiftTree,
    Objective,
    build_lift_tree,
)
from attempt_lab.planning.lightgbm import decision_frame, score_lift_decisions
from attempt_lab.planning.loads import RecordEligibility, RecordRule
from attempt_lab.planning.support import OPENER_TAIL_FLOOR, OpenerSupport, candidate_support


def _support_details(history: History, probability: float) -> dict:
    threshold = LOW_CHOICE_PROBABILITY if history else OPENER_TAIL_FLOOR
    return {
        "kind": "jump_band" if history else "opener_upper_tail",
        "frequency": float(probability) if np.isfinite(probability) else None,
        "low_support": bool(probability <= threshold),
    }


def _observed_coverage(
    observed: pl.DataFrame,
    model: MonotonicAttemptModel,
    opener: OpenerSupport,
    jumps: WeightChoiceModel,
) -> list[dict]:
    support = candidate_support(observed, opener, jumps)
    prediction = model.predict(observed)
    return (
        observed.select("split", "lift", "attempt_num", "made")
        .with_columns(pl.Series("_support", support), pl.Series("_p", prediction))
        .with_columns(
            pl.when(pl.col("_support").is_nan())
            .then(pl.lit("unknown"))
            .when(
                pl.col("_support")
                <= pl.when(pl.col("attempt_num") == 1)
                .then(OPENER_TAIL_FLOOR)
                .otherwise(LOW_CHOICE_PROBABILITY)
            )
            .then(pl.lit("low"))
            .otherwise(pl.lit("observed"))
            .alias("support"),
        )
        .group_by("split", "lift", "attempt_num", "support")
        .agg(
            pl.len().alias("attempts"),
            pl.col("made").mean().alias("make_rate"),
            pl.col("_p").mean().alias("mean_make_forecast"),
        )
        .sort("split", "lift", "attempt_num", "support")
        .to_dicts()
    )


def _replay_lift(
    lift: dict,
    context: pl.DataFrame,
    model: MonotonicAttemptModel,
    record: RecordRule,
    banked: float,
    target: float | None,
    openers: OpenerSupport,
    jumps: WeightChoiceModel,
) -> dict:
    menu = prior_load_menu(context, record)
    score = partial(score_lift_decisions, model, context)
    tree = build_lift_tree(menu, score)
    decisions = [
        Decision(history, load)
        for history, values in tree.probabilities.items()
        for load, _ in values
    ]
    support = dict(
        zip(
            decisions,
            candidate_support(decision_frame(context, decisions), openers, jumps),
            strict=True,
        )
    )
    historical_prefix: History = ()
    # Historical prefixes remain auditable even when they are outside the planner menu.
    for row in lift["attempts"]:
        if historical_prefix not in tree.probabilities:
            subtree = build_lift_tree(menu, score, history=historical_prefix)
            tree.probabilities.update(subtree.probabilities)
            added = [
                Decision(history, kg)
                for history, values in subtree.probabilities.items()
                for kg, _ in values
                if Decision(history, kg) not in support
            ]
            support.update(
                zip(
                    added,
                    candidate_support(decision_frame(context, added), openers, jumps),
                    strict=True,
                )
            )
        historical_prefix = (*historical_prefix, Attempt(row["chosen_kg"], row["made"]))

    def restricted(include_jumps: bool) -> LiftTree:
        return LiftTree(
            {
                history: tuple(
                    (load, p)
                    for load, p in values
                    if (history and not include_jumps)
                    or not _support_details(history, support[Decision(history, load)])[
                        "low_support"
                    ]
                )
                for history, values in tree.probabilities.items()
            }
        )

    policies = {
        "baseline": tree,
        "opener_support": restricted(False),
        "opener_and_jump_support": restricted(True),
    }
    opener_kg = lift["attempts"][0]["chosen_kg"]
    fixed_opener = tuple((load, p) for load, p in tree.probabilities[()] if load == opener_kg)
    if fixed_opener:
        policies["fixed_opener_and_jump_support"] = LiftTree(
            {
                **policies["opener_and_jump_support"].probabilities,
                (): fixed_opener,
            }
        )
    objectives = {"expected_total": Objective(banked)}
    if target is not None:
        objectives["target"] = Objective(banked, target_total_kg=target)

    result = []
    history: History = ()
    for row in lift["attempts"]:
        observed = Decision(history, row["chosen_kg"])
        observed_support = support.get(observed)
        if observed_support is None:
            observed_support = candidate_support(
                decision_frame(context, [observed]), openers, jumps
            )[0]
        choices = {}
        for name, policy in policies.items():
            choices[name] = {}
            for label, objective in objectives.items():
                selected = policy.solve(objective, history).chosen
                chosen_support = (
                    None
                    if selected.weight_kg is None
                    else _support_details(history, support[Decision(history, selected.weight_kg)])
                )
                choices[name][label] = {**asdict(selected), "support": chosen_support}
        result.append(
            {
                "attempt_num": row["attempt_num"],
                "called_kg": row["chosen_kg"],
                "called_support": _support_details(history, observed_support),
                "candidate_counts": {
                    name: len(policy.probabilities[history]) for name, policy in policies.items()
                },
                "policies": choices,
            }
        )
        history = (*history, Attempt(row["chosen_kg"], row["made"]))
    return {"lift": lift["lift"], "attempts": result, "target_total_kg": target}


def _replay_case(
    case: dict, processed_dir: Path, target: float, openers: OpenerSupport, jumps: WeightChoiceModel
) -> dict:
    meet = case["meet"]
    metadata, states, model = load_case(
        meet["name"], processed_dir, date.fromisoformat(meet["date"])
    )
    if any(metadata[key] != case[key] for key in ("meet", "model", "provenance")):
        raise ValueError("Case replay and planner support inputs differ")
    lifts = []
    banked = 0.0
    for lift in case["lifts"]:
        name = lift["lift"]
        record_kg = case["applicable_records_kg"].get(name)
        record = RecordRule(RecordEligibility.ELIGIBLE, record_kg) if record_kg else RecordRule()
        opener = states.filter(pl.col("lift") == name, pl.col("attempt_num") == 1)
        lifts.append(
            _replay_lift(
                lift,
                opener,
                model,
                record,
                banked,
                target if name == "deadlift" else None,
                openers,
                jumps,
            )
        )
        if lift["recorded_best_kg"] is None:
            break
        banked += lift["recorded_best_kg"]
    return {"meet": meet, "lifts": lifts}


def run_audit(processed_dir: Path, cases: list[tuple[dict, float]]) -> dict:
    attempts, artifact, provenance, model = load_reference(processed_dir)
    reference_report = json.loads((processed_dir / REFERENCE_REPORT).read_text(encoding="utf-8"))
    choice_report, choice_bundle = load_attempt_artifact(
        processed_dir,
        CHOICE_REPORT,
        provenance=provenance,
        prior_policy=reference_report["prior_policy"],
        build_target="model-alternatives",
    )
    if choice_report["source_artifacts"][0]["sha256"] != artifact["sha256"]:
        raise ValueError("Jump-choice support and the frozen reference use different model inputs")
    jumps = WeightChoiceModel.from_dict(choice_bundle["models"]["weight_choice"])
    eligible = eligible_attempts(
        attach_s1v2_context(attempts, processed_dir=processed_dir).filter(HAS_HISTORY)
    )
    print("Fitting opener tails on training-period calls ...", flush=True)
    training_openers = (
        eligible.filter(pl.col("split") == "train", pl.col("attempt_num") == 1)
        .select("lift", "Sex", "strength_mean_kg", "weight_kg")
        .collect()
    )
    openers = OpenerSupport.fit(training_openers)
    replays = []
    for case, target in cases:
        print(f"Replaying {case['meet']['name']} ...", flush=True)
        replays.append(_replay_case(case, processed_dir, target, openers, jumps))
    print("Measuring observed-call coverage on validation and test ...", flush=True)
    observed = eligible.filter(
        pl.col("split").is_in(["val", "test"]),
        (pl.col("attempt_num") == 1)
        | (
            pl.col("prev_weight_kg").is_finite()
            & (pl.col("prev_weight_kg") > 0)
            & pl.col("prev_made").is_in([0, 1])
        ),
    ).collect()
    coverage = _observed_coverage(observed, model, openers, jumps)
    del observed
    return {
        "make_model": artifact,
        "choice_model": choice_report["model_artifact"],
        "provenance": provenance,
        "thresholds": {"opener_upper_tail": OPENER_TAIL_FLOOR, "jump_band": LOW_CHOICE_PROBABILITY},
        "training_openers": training_openers.height,
        "observed_coverage": coverage,
        "case_replays": replays,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument(
        "--case", action="append", nargs=2, required=True, metavar=("FILE", "TARGET")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [
        (json.loads(Path(path).read_text(encoding="utf-8")), float(target))
        for path, target in args.case
    ]
    report = run_audit(args.processed_dir, cases)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

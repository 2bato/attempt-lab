"""Exact backward induction for the remaining attempts on one lift."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

from attempt_lab.planning.loads import RecordEligibility, RecordRule, record_loads, standard_loads


@dataclass(frozen=True)
class Attempt:
    weight_kg: float
    made: bool


History = tuple[Attempt, ...]


@dataclass(frozen=True)
class Decision:
    history: History
    weight_kg: float


ScoreDecisions = Callable[[Sequence[Decision]], Sequence[float]]


@dataclass(frozen=True)
class LoadMenu:
    """The lifter's available load range on this lift, including future rounds."""

    low_kg: float
    high_kg: float
    record: RecordRule = RecordRule()
    round_bounds_kg: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.low_kg) and math.isfinite(self.high_kg)) or not (
            0 < self.low_kg <= self.high_kg
        ):
            raise ValueError("Expected a finite positive load range")
        if self.round_bounds_kg is not None and (
            len(self.round_bounds_kg) != 3
            or any(
                not (self.low_kg <= low <= high <= self.high_kg)
                for low, high in self.round_bounds_kg
            )
        ):
            raise ValueError("Supply three round ranges within the overall load range")

    def candidates(self, history: History) -> tuple[float, ...]:
        previous = history[-1] if history else None
        weight = previous.weight_kg if previous else None
        made = previous.made if previous else False
        low, high = (
            (self.low_kg, self.high_kg)
            if self.round_bounds_kg is None
            else (self.round_bounds_kg[len(history)])
        )
        standard = standard_loads(low, high, weight, made)
        if self.record.eligibility != RecordEligibility.ELIGIBLE:
            return standard
        record = max(self.record.record_kg, _best(history))
        chips = record_loads(low, high, weight, made, record)
        return tuple(sorted(set(standard).union(chips)))


def _best(history: History) -> float:
    return max((attempt.weight_kg for attempt in history if attempt.made), default=0.0)


@dataclass(frozen=True)
class Objective:
    """When a target is specified, maximize its probability first."""

    banked_kg: float = 0.0
    bombout_penalty_kg: float = 0.0
    target_total_kg: float | None = None

    def __post_init__(self) -> None:
        if any(not math.isfinite(v) or v < 0 for v in (self.banked_kg, self.bombout_penalty_kg)):
            raise ValueError("The subtotal and bomb-out penalty must be finite and nonnegative")
        if self.target_total_kg is not None and (
            not math.isfinite(self.target_total_kg) or self.target_total_kg <= 0
        ):
            raise ValueError("The target total must be finite and positive")


@dataclass(frozen=True)
class Value:
    expected_total_kg: float
    bombout_probability: float
    target_probability: float | None


@dataclass(frozen=True)
class Action:
    weight_kg: float | None
    make_probability: float | None
    value: Value


@dataclass(frozen=True)
class Plan:
    chosen: Action
    alternatives: tuple[Action, ...]


@dataclass(frozen=True)
class LiftTree:
    """A scored tree reusable across objectives and observed-prefix replays."""

    probabilities: dict[History, tuple[tuple[float, float], ...]]

    def solve(self, objective: Objective, history: History = ()) -> Plan:
        target = objective.target_total_kg

        def terminal(past: History) -> Action:
            best = _best(past)
            total = objective.banked_kg + best if best else 0.0
            return Action(
                None,
                None,
                Value(total, float(best == 0), None if target is None else float(total >= target)),
            )

        def rank(action: Action) -> tuple[float, float, float]:
            value = action.value
            expected_utility = (
                value.expected_total_kg - objective.bombout_penalty_kg * value.bombout_probability
            )
            return value.target_probability or 0, expected_utility, -value.bombout_probability

        @cache
        def best_action(past: History) -> Action:
            return max(actions(past), key=rank)

        def actions(past: History) -> tuple[Action, ...]:
            options = [terminal(past)]
            if len(past) == 3:
                return tuple(options)
            for weight, p in self.probabilities[past]:
                make = best_action((*past, Attempt(weight, True))).value
                miss = best_action((*past, Attempt(weight, False))).value
                options.append(
                    Action(
                        weight,
                        p,
                        Value(
                            p * make.expected_total_kg + (1 - p) * miss.expected_total_kg,
                            p * make.bombout_probability + (1 - p) * miss.bombout_probability,
                            None
                            if target is None
                            else p * make.target_probability + (1 - p) * miss.target_probability,
                        ),
                    )
                )
            return tuple(options)

        alternatives = actions(history)
        return Plan(max(alternatives, key=rank), alternatives)


def build_lift_tree(
    menu: LoadMenu,
    score: ScoreDecisions,
    *,
    history: History = (),
) -> LiftTree:
    """Batch-score every reachable state on a load menu fixed before the lift."""
    if len(history) > 3:
        raise ValueError("A lift has at most three attempts")
    if any(not math.isfinite(a.weight_kg) or a.weight_kg <= 0 for a in history):
        raise ValueError("Attempt weights must be finite and positive")
    frontier = [history]
    action_sets = {}
    for slot in range(len(history), 3):
        following = []
        for past in frontier:
            candidates = menu.candidates(past)
            action_sets[past] = candidates
            if slot < 2:
                following.extend(
                    (*past, Attempt(weight, made))
                    for weight in candidates
                    for made in (False, True)
                )
        frontier = following
    decisions = [
        Decision(past, weight) for past, weights in action_sets.items() for weight in weights
    ]
    predicted = tuple(map(float, score(decisions))) if decisions else ()
    if len(decisions) != len(predicted) or any(not 0 <= p <= 1 for p in predicted):
        raise ValueError("Expected one valid probability for each decision")
    scores = iter(predicted)
    return LiftTree(
        {
            past: tuple((weight, next(scores)) for weight in weights)
            for past, weights in action_sets.items()
        }
    )

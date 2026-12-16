"""Exact backward induction for the remaining attempts on one lift."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cache

import numpy as np
from numpy.typing import NDArray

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
    max_jump_pct: tuple[float | None, float | None] | None = None
    repeat_only_after_miss: bool = False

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
        if self.max_jump_pct is not None and (
            len(self.max_jump_pct) != 2
            or any(
                cap is not None and (not math.isfinite(cap) or cap < 0)
                for cap in self.max_jump_pct
            )
        ):
            raise ValueError("Supply two finite nonnegative jump caps (or None)")

    def candidates(self, history: History) -> tuple[float, ...]:
        previous = history[-1] if history else None
        weight = previous.weight_kg if previous else None
        made = previous.made if previous else False
        low, high = (
            (self.low_kg, self.high_kg)
            if self.round_bounds_kg is None
            else (self.round_bounds_kg[len(history)])
        )
        if self.repeat_only_after_miss and previous is not None and not made:
            return (weight,) if low - 1e-9 <= weight <= high + 1e-9 else ()
        standard = standard_loads(low, high, weight, made)
        if self.record.eligibility != RecordEligibility.ELIGIBLE:
            candidates = standard
        else:
            record = max(self.record.record_kg, _best(history))
            chips = record_loads(low, high, weight, made, record)
            candidates = tuple(sorted(set(standard).union(chips)))
        in_bounds = (
            self.max_jump_pct is not None
            and previous is not None
            and made
            and len(history) in (1, 2)
        )
        if in_bounds:
            cap = self.max_jump_pct[len(history) - 1]
            if cap is not None:
                limit = weight * (1.0 + cap) + 1e-9
                candidates = tuple(load for load in candidates if load <= limit)
        return candidates


def _best(history: History) -> float:
    return max((attempt.weight_kg for attempt in history if attempt.made), default=0.0)


@dataclass(frozen=True)
class Objective:
    """When a target is specified, maximize its probability first."""

    banked_kg: float = 0.0
    bombout_penalty_kg: float = 0.0
    target_total_kg: float | None = None
    risk_aversion: float = 0.0
    miss_tax_kg: float = 0.0
    utility_reference_kg: float = 0.0

    def __post_init__(self) -> None:
        if any(
            not math.isfinite(v) or v < 0
            for v in (
                self.banked_kg,
                self.bombout_penalty_kg,
                self.risk_aversion,
                self.miss_tax_kg,
                self.utility_reference_kg,
            )
        ):
            raise ValueError("Objective weights and penalties must be finite and nonnegative")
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
class _DepthLayer:
    states: tuple[History, ...]
    state_index: dict[History, int]
    state_best_kg: NDArray[np.float64]
    offsets: NDArray[np.int64]
    edge_state: NDArray[np.int64]
    edge_weights: NDArray[np.float64]
    edge_probs: NDArray[np.float64]
    is_terminal: NDArray[np.bool_]
    make_child: NDArray[np.int64]
    miss_child: NDArray[np.int64]
    make_best_kg: NDArray[np.float64]
    miss_best_kg: NDArray[np.float64]


@dataclass(frozen=True)
class _CompiledTree:
    signature: tuple[int, int]
    layers: dict[int, _DepthLayer]


def _lexmax_first_per_state(
    r0: NDArray[np.float64],
    r1: NDArray[np.float64],
    r2: NDArray[np.float64],
    offsets: NDArray[np.int64],
    edge_state: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Return the first edge index achieving the lexicographic max (r0, r1, r2) per state."""
    max_r0 = np.maximum.reduceat(r0, offsets)
    m0 = r0 == max_r0[edge_state]
    max_r1 = np.maximum.reduceat(np.where(m0, r1, -np.inf), offsets)
    m1 = m0 & (r1 == max_r1[edge_state])
    max_r2 = np.maximum.reduceat(np.where(m1, r2, -np.inf), offsets)
    is_best = m1 & (r2 == max_r2[edge_state])
    n_edges = r0.size
    return np.minimum.reduceat(np.where(is_best, np.arange(n_edges), n_edges), offsets)


def _compile_tree(
    probabilities: dict[History, tuple[tuple[float, float], ...]],
) -> _CompiledTree | None:
    """Compile a LiftTree dict into flat NumPy CSR layers by depth (0, 1, 2)."""
    by_depth: dict[int, list[History]] = {0: [], 1: [], 2: []}
    total_edges = 0
    for past, options in probabilities.items():
        total_edges += len(options)
        depth = len(past)
        if depth in by_depth:
            by_depth[depth].append(past)
        elif depth != 3:
            return None

    layers: dict[int, _DepthLayer] = {}
    for depth in (2, 1, 0):
        states = tuple(by_depth[depth])
        if not states:
            continue
        state_index = {past: idx for idx, past in enumerate(states)}
        child_index = layers[depth + 1].state_index if depth < 2 else {}

        offsets: list[int] = []
        edge_state: list[int] = []
        edge_weights: list[float] = []
        edge_probs: list[float] = []
        is_terminal: list[bool] = []
        make_child: list[int] = []
        miss_child: list[int] = []
        make_best_kg: list[float] = []
        miss_best_kg: list[float] = []
        state_best = np.empty(len(states), dtype=np.float64)

        cursor = 0
        for s_idx, past in enumerate(states):
            best = _best(past)
            state_best[s_idx] = best
            offsets.append(cursor)
            # Edge 0 is always the terminal (pass remaining attempts) option.
            edge_state.append(s_idx)
            edge_weights.append(np.nan)
            edge_probs.append(np.nan)
            is_terminal.append(True)
            make_child.append(-1)
            miss_child.append(-1)
            make_best_kg.append(best)
            miss_best_kg.append(best)
            cursor += 1

            for weight, prob in probabilities[past]:
                edge_state.append(s_idx)
                edge_weights.append(weight)
                edge_probs.append(prob)
                is_terminal.append(False)
                if depth == 2:
                    make_child.append(-1)
                    miss_child.append(-1)
                    make_best_kg.append(max(best, weight))
                    miss_best_kg.append(best)
                else:
                    mc = child_index.get((*past, Attempt(weight, True)))
                    xc = child_index.get((*past, Attempt(weight, False)))
                    if mc is None or xc is None:
                        return None
                    make_child.append(mc)
                    miss_child.append(xc)
                    make_best_kg.append(0.0)
                    miss_best_kg.append(0.0)
                cursor += 1

        layers[depth] = _DepthLayer(
            states=states,
            state_index=state_index,
            state_best_kg=state_best,
            offsets=np.asarray(offsets, dtype=np.int64),
            edge_state=np.asarray(edge_state, dtype=np.int64),
            edge_weights=np.asarray(edge_weights, dtype=np.float64),
            edge_probs=np.asarray(edge_probs, dtype=np.float64),
            is_terminal=np.asarray(is_terminal, dtype=bool),
            make_child=np.asarray(make_child, dtype=np.int64),
            miss_child=np.asarray(miss_child, dtype=np.int64),
            make_best_kg=np.asarray(make_best_kg, dtype=np.float64),
            miss_best_kg=np.asarray(miss_best_kg, dtype=np.float64),
        )
    return _CompiledTree((len(probabilities), total_edges), layers)


@dataclass(frozen=True)
class LiftTree:
    """A scored tree reusable across objectives and observed-prefix replays."""

    probabilities: dict[History, tuple[tuple[float, float], ...]]
    _compiled_cache: dict[str, _CompiledTree | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def _get_compiled(self) -> _CompiledTree | None:
        signature = (len(self.probabilities), sum(len(v) for v in self.probabilities.values()))
        cached = self._compiled_cache.get("tree")
        if cached is not None and cached.signature == signature:
            return cached
        compiled = _compile_tree(self.probabilities)
        self._compiled_cache["tree"] = compiled
        return compiled

    def _solve_recursive(self, objective: Objective, history: History = ()) -> Plan:
        target = objective.target_total_kg
        gamma = objective.risk_aversion
        miss_tax = objective.miss_tax_kg
        ref = objective.utility_reference_kg

        def terminal_utility(best: float) -> float:
            if best == 0.0:
                return -objective.bombout_penalty_kg
            if gamma == 0.0:
                return objective.banked_kg + best
            scaled = max(-500.0, min(700.0, gamma * (best - ref)))
            return objective.banked_kg + ref - math.expm1(-scaled) / gamma

        def terminal(past: History) -> tuple[Action, float]:
            best = _best(past)
            total = objective.banked_kg + best if best else 0.0
            action = Action(
                None,
                None,
                Value(total, float(best == 0), None if target is None else float(total >= target)),
            )
            return action, terminal_utility(best)

        def rank(item: tuple[Action, float]) -> tuple[float, float, float]:
            action, exp_u = item
            return action.value.target_probability or 0.0, exp_u, -action.value.bombout_probability

        @cache
        def best_item(past: History) -> tuple[Action, float]:
            return max(items(past), key=rank)

        def items(past: History) -> tuple[tuple[Action, float], ...]:
            options = [terminal(past)]
            if len(past) == 3:
                return tuple(options)
            for weight, p in self.probabilities[past]:
                make_act, make_u = best_item((*past, Attempt(weight, True)))
                miss_act, miss_u = best_item((*past, Attempt(weight, False)))
                make = make_act.value
                miss = miss_act.value
                exp_u = p * make_u + (1.0 - p) * (miss_u - miss_tax)
                options.append(
                    (
                        Action(
                            weight,
                            p,
                            Value(
                                p * make.expected_total_kg + (1 - p) * miss.expected_total_kg,
                                p * make.bombout_probability + (1 - p) * miss.bombout_probability,
                                None
                                if target is None
                                else (
                                    p * make.target_probability
                                    + (1 - p) * miss.target_probability
                                ),
                            ),
                        ),
                        exp_u,
                    )
                )
            return tuple(options)

        evaluated = items(history)
        best_action, _ = max(evaluated, key=rank)
        return Plan(best_action, tuple(action for action, _ in evaluated))

    def solve(self, objective: Objective, history: History = ()) -> Plan:
        root_depth = len(history)
        if root_depth >= 3:
            return self._solve_recursive(objective, history)
        compiled = self._get_compiled()
        if compiled is None or root_depth not in compiled.layers:
            return self._solve_recursive(objective, history)
        root_layer = compiled.layers[root_depth]
        root_idx = root_layer.state_index.get(history)
        if root_idx is None:
            return self._solve_recursive(objective, history)

        target = objective.target_total_kg
        banked = objective.banked_kg
        penalty = objective.bombout_penalty_kg
        gamma = objective.risk_aversion
        miss_tax = objective.miss_tax_kg
        ref = objective.utility_reference_kg

        state_expected: dict[int, NDArray[np.float64]] = {}
        state_util: dict[int, NDArray[np.float64]] = {}
        state_bomb: dict[int, NDArray[np.float64]] = {}
        state_target: dict[int, NDArray[np.float64]] = {}
        root_result: tuple[
            NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None, int
        ] | None = None

        def _util(best_arr: NDArray[np.float64]) -> NDArray[np.float64]:
            if gamma == 0.0:
                return np.where(best_arr > 0, banked + best_arr, -penalty)
            diff = np.where(best_arr > 0, best_arr - ref, 0.0)
            scaled = np.clip(gamma * diff, -500.0, 700.0)
            return np.where(
                best_arr > 0, banked + ref - np.expm1(-scaled) / gamma, -penalty
            )

        for depth in range(2, root_depth - 1, -1):
            layer = compiled.layers.get(depth)
            if layer is None:
                return self._solve_recursive(objective, history)
            term = layer.is_terminal
            p = layer.edge_probs
            term_best = layer.state_best_kg[layer.edge_state]
            term_tot = np.where(term_best > 0, banked + term_best, 0.0)
            term_bomb = (term_best == 0).astype(np.float64)
            term_u = _util(term_best)

            if depth == 2:
                mk_tot = np.where(layer.make_best_kg > 0, banked + layer.make_best_kg, 0.0)
                ms_tot = np.where(layer.miss_best_kg > 0, banked + layer.miss_best_kg, 0.0)
                mk_bomb = (layer.make_best_kg == 0).astype(np.float64)
                ms_bomb = (layer.miss_best_kg == 0).astype(np.float64)
                mk_u = _util(layer.make_best_kg)
                ms_u = _util(layer.miss_best_kg)
                if target is not None:
                    mk_tgt = (mk_tot >= target).astype(np.float64)
                    ms_tgt = (ms_tot >= target).astype(np.float64)
            else:
                child_exp = state_expected[depth + 1]
                child_u = state_util[depth + 1]
                child_bomb = state_bomb[depth + 1]
                mk_idx = np.where(term, 0, layer.make_child)
                ms_idx = np.where(term, 0, layer.miss_child)
                mk_tot = child_exp[mk_idx]
                ms_tot = child_exp[ms_idx]
                mk_u = child_u[mk_idx]
                ms_u = child_u[ms_idx]
                mk_bomb = child_bomb[mk_idx]
                ms_bomb = child_bomb[ms_idx]
                if target is not None:
                    child_tgt = state_target[depth + 1]
                    mk_tgt = child_tgt[mk_idx]
                    ms_tgt = child_tgt[ms_idx]

            edge_exp = np.where(term, term_tot, p * mk_tot + (1.0 - p) * ms_tot)
            edge_u = np.where(term, term_u, p * mk_u + (1.0 - p) * (ms_u - miss_tax))
            edge_bomb = np.where(term, term_bomb, p * mk_bomb + (1.0 - p) * ms_bomb)
            if target is not None:
                term_tgt = (term_tot >= target).astype(np.float64)
                edge_tgt = np.where(term, term_tgt, p * mk_tgt + (1.0 - p) * ms_tgt)
                r0 = edge_tgt
            else:
                edge_tgt = None
                r0 = np.zeros_like(edge_exp)

            r1 = edge_u
            r2 = -edge_bomb
            best_edges = _lexmax_first_per_state(r0, r1, r2, layer.offsets, layer.edge_state)

            if depth == root_depth:
                root_result = (edge_exp, edge_bomb, edge_tgt, int(best_edges[root_idx]))
                break

            state_expected[depth] = edge_exp[best_edges]
            state_util[depth] = edge_u[best_edges]
            state_bomb[depth] = edge_bomb[best_edges]
            if edge_tgt is not None:
                state_target[depth] = edge_tgt[best_edges]

        assert root_result is not None
        edge_exp, edge_bomb, edge_tgt, chosen_edge = root_result
        start = int(root_layer.offsets[root_idx])
        end = (
            int(root_layer.offsets[root_idx + 1])
            if root_idx + 1 < len(root_layer.offsets)
            else int(root_layer.edge_weights.size)
        )
        alternatives = tuple(
            Action(
                None if root_layer.is_terminal[e] else float(root_layer.edge_weights[e]),
                None if root_layer.is_terminal[e] else float(root_layer.edge_probs[e]),
                Value(
                    float(edge_exp[e]),
                    float(edge_bomb[e]),
                    None if edge_tgt is None else float(edge_tgt[e]),
                ),
            )
            for e in range(start, end)
        )
        return Plan(alternatives[chosen_edge - start], alternatives)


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

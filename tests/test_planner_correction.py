"""Tests for vectorized LiftTree parity and strictly monotone sparse-support correction."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from attempt_lab.models.weight_choice import JUMP_LABELS
from attempt_lab.planning.correction import (
    SparseMonotoneScorer,
    upper_tail_jump_support,
    upper_tail_support,
)
from attempt_lab.planning.lift import (
    Attempt,
    Decision,
    LiftTree,
    LoadMenu,
    Objective,
    build_lift_tree,
)
from attempt_lab.planning.loads import RecordEligibility, RecordRule
from attempt_lab.planning.support import OpenerSupport


def _assert_plans_equal(actual, expected) -> None:
    assert actual.chosen.weight_kg == expected.chosen.weight_kg
    assert actual.chosen.make_probability == pytest.approx(
        expected.chosen.make_probability, abs=1e-12
    )
    assert actual.chosen.value.expected_total_kg == pytest.approx(
        expected.chosen.value.expected_total_kg, abs=1e-12
    )
    assert actual.chosen.value.bombout_probability == pytest.approx(
        expected.chosen.value.bombout_probability, abs=1e-12
    )
    if expected.chosen.value.target_probability is None:
        assert actual.chosen.value.target_probability is None
    else:
        assert actual.chosen.value.target_probability == pytest.approx(
            expected.chosen.value.target_probability, abs=1e-12
        )
    assert len(actual.alternatives) == len(expected.alternatives)
    for a, e in zip(actual.alternatives, expected.alternatives, strict=True):
        assert a.weight_kg == e.weight_kg
        assert a.value.expected_total_kg == pytest.approx(e.value.expected_total_kg, abs=1e-12)
        assert a.value.bombout_probability == pytest.approx(
            e.value.bombout_probability, abs=1e-12
        )


def test_vectorized_solve_matches_recursive_across_objectives_and_records() -> None:
    """Vectorized backward induction matches recursive DP to 1e-12 on random and record trees."""
    rng = np.random.default_rng(123)

    def score(decisions: list[Decision]) -> list[float]:
        return [
            float(
                np.clip(
                    0.95 - (d.weight_kg - 180.0) * 0.02 + rng.uniform(-0.02, 0.02), 0.05, 0.99
                )
            )
            for d in decisions
        ]

    menu = LoadMenu(180.0, 200.0, RecordRule(RecordEligibility.ELIGIBLE, 196.0))
    tree = build_lift_tree(menu, score)

    for penalty in (0.0, 250.0, 1_500.0):
        for target in (None, 600.0, 610.0):
            obj = Objective(banked_kg=415.0, bombout_penalty_kg=penalty, target_total_kg=target)
            _assert_plans_equal(tree.solve(obj), tree._solve_recursive(obj))
            prefix1 = (Attempt(185.0, True),)
            _assert_plans_equal(tree.solve(obj, prefix1), tree._solve_recursive(obj, prefix1))
            prefix2 = (Attempt(185.0, True), Attempt(197.0, True))
            _assert_plans_equal(tree.solve(obj, prefix2), tree._solve_recursive(obj, prefix2))


def test_vectorized_solve_tie_breaking_and_mutation_cache_invalidation() -> None:
    """First-wins lexicographic tie-breaking and post-mutation cache invalidation hold."""
    # Exact tie between terminal pass and candidate weights when p=0 or identical values
    menu = LoadMenu(100.0, 105.0)
    tree = build_lift_tree(menu, lambda rows: [0.5] * len(rows))
    obj = Objective(banked_kg=300.0, bombout_penalty_kg=0.0)
    _assert_plans_equal(tree.solve(obj), tree._solve_recursive(obj))

    # Exact tie on terminal vs attempt at depth 2 with p=0
    tied_tree = LiftTree(
        {
            (Attempt(100.0, True), Attempt(105.0, False)): ((105.0, 0.0), (107.5, 0.0)),
        }
    )
    h = (Attempt(100.0, True), Attempt(105.0, False))
    _assert_plans_equal(tied_tree.solve(obj, h), tied_tree._solve_recursive(obj, h))

    # Mutate tree.probabilities via .update() like planner_support.py does
    sub = build_lift_tree(LoadMenu(110.0, 112.5), lambda rows: [0.8] * len(rows), history=h)
    tree.probabilities.update(sub.probabilities)
    _assert_plans_equal(tree.solve(obj, h), tree._solve_recursive(obj, h))


def test_upper_tail_support_and_sparse_scorer_are_monotone_across_plateaus() -> None:
    """Upper-tail survival is non-increasing and smooth blend breaks flat LightGBM plateaus."""

    class _FlatBase:
        def predict(self, frame: pl.DataFrame) -> np.ndarray:
            return np.full(frame.height, 0.40)

    class _SmoothModel:
        def predict(self, frame: pl.DataFrame) -> np.ndarray:
            # Smooth strictly decreasing curve in weight_kg
            w = frame["weight_kg"].to_numpy()
            return 1.0 / (1.0 + np.exp((w - 290.0) / 10.0))

    class _FakeJumps:
        def predict(self, frame: pl.DataFrame) -> np.ndarray:
            # 5 jump bands: repeat, 0-2.5%, 2.5-5%, 5-10%, >10%
            row = np.array([0.0, 0.25, 0.45, 0.25, 0.05])
            assert len(row) == len(JUMP_LABELS)
            return np.tile(row, (frame.height, 1))

    openers = OpenerSupport.fit(
        pl.DataFrame(
            {
                "lift": ["deadlift"] * 600,
                "Sex": ["M"] * 600,
                "strength_mean_kg": [280.0] * 600,
                "weight_kg": np.linspace(235.0, 275.0, 600),
            }
        )
    )

    later = pl.DataFrame(
        {
            "attempt_num": [3] * 6,
            "lift": ["deadlift"] * 6,
            "Sex": ["M"] * 6,
            "strength_mean_kg": [280.0] * 6,
            "prev_weight_kg": [275.0] * 6,
            "prev_made": [1] * 6,
            "weight_kg": [277.5, 280.0, 285.0, 290.0, 300.0, 310.0],
        }
    )
    tails = upper_tail_jump_support(later, _FakeJumps())
    assert np.all(np.diff(tails) <= 1e-12)
    assert tails[0] == pytest.approx(1.0)  # 0-2.5% band has survival 1.0
    assert tails[-1] == pytest.approx(0.05)  # >10% band has survival 0.05

    scorer = SparseMonotoneScorer(
        base_model=_FlatBase(),
        smooth_model=_SmoothModel(),
        openers=openers,
        jumps=_FakeJumps(),
        smooth_alpha=0.15,
        opener_tail_beta=0.5,
        later_tail_beta=0.5,
        opener_tail_threshold=0.05,
        later_tail_threshold=0.10,
    )
    preds = scorer.predict(later)
    # Strictly decreasing even though _FlatBase is identical (0.40) on every candidate
    assert np.all(np.diff(preds) < 0)

    opener_grid = pl.DataFrame(
        {
            "attempt_num": [1] * 4,
            "lift": ["deadlift"] * 4,
            "Sex": ["M"] * 4,
            "strength_mean_kg": [280.0] * 4,
            "prev_weight_kg": [None] * 4,
            "prev_made": [None] * 4,
            "weight_kg": [255.0, 270.0, 285.0, 300.0],
        }
    )
    opener_tails = upper_tail_support(opener_grid, openers, _FakeJumps())
    assert np.all(np.diff(opener_tails) <= 1e-12)
    assert np.all(np.diff(scorer.predict(opener_grid)) < 0)

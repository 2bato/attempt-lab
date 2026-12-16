"""Tests for vectorized LiftTree parity and strictly monotone sparse-support correction."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from attempt_lab.models.weight_choice import JUMP_LABELS
from attempt_lab.planning.correction import (
    SparseMonotoneScorer,
    predict_anchored_smooth,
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


def test_predict_anchored_smooth_preserves_standard_grid_and_smooths_chips() -> None:
    """Standard 2.5 kg grids pass through unchanged while 0.5 kg chips interpolate smoothly."""

    class _StepBase:
        def predict(self, frame: pl.DataFrame) -> np.ndarray:
            w = frame["weight_kg"].to_numpy()
            # Sudden tree cliff right at 198.2 kg
            return np.where(w < 198.2, 0.50, 0.30)

    class _SmoothModel:
        def predict(self, frame: pl.DataFrame) -> np.ndarray:
            w = frame["weight_kg"].to_numpy()
            return 1.0 / (1.0 + np.exp((w - 195.0) / 8.0))

    scorer = SparseMonotoneScorer(
        base_model=_StepBase(),
        smooth_model=_SmoothModel(),
        smooth_alpha=0.02,
    )
    state = pl.DataFrame(
        {
            "attempt_num": [3],
            "lift": ["bench"],
            "prev_weight_kg": [180.0],
            "prev_made": [1],
            "weight_kg": [185.0],
            "made": [0],
        }
    )

    standard = np.array([185.0, 187.5, 190.0, 192.5, 195.0, 197.5, 200.0])
    standard_frame = state.drop("weight_kg", "made").join(
        pl.DataFrame({"weight_kg": standard.tolist()}), how="cross"
    )
    assert predict_anchored_smooth(state, standard, scorer) == pytest.approx(
        scorer.predict(standard_frame), abs=1e-12
    )

    chips = np.arange(195.0, 200.1, 0.5)
    smoothed = predict_anchored_smooth(state, chips, scorer)
    # Anchors at 195.0, 197.5, 200.0 match standard grid predictions exactly
    anchor_preds = predict_anchored_smooth(state, np.array([195.0, 197.5, 200.0]), scorer)
    assert smoothed[0] == pytest.approx(anchor_preds[0], abs=1e-12)
    assert smoothed[5] == pytest.approx(anchor_preds[1], abs=1e-12)
    assert smoothed[10] == pytest.approx(anchor_preds[2], abs=1e-12)
    # Strictly decreasing across every 0.5 kg step without the sudden cliff between 198.0 and 198.5
    diffs = np.diff(smoothed)
    assert np.all(diffs < 0)
    assert np.max(np.abs(diffs)) < 0.08


def test_bounded_menu_and_risk_averse_objective_match_recursive() -> None:
    """Vectorized solve matches recursive under jump caps, miss tax, and risk aversion."""
    menu = LoadMenu(
        240.0,
        290.0,
        max_jump_pct=(0.065, 0.065),
        repeat_only_after_miss=True,
    )
    assert menu.candidates((Attempt(240.0, False),)) == (240.0,)
    after_make = menu.candidates((Attempt(240.0, True),))
    assert max(after_make) <= 240.0 * 1.065 + 1e-9

    def score(decisions: list[Decision]) -> list[float]:
        # Make big A2 jump tempting in pure EV, risky on two-shot repeat
        probs = []
        for d in decisions:
            last_miss = bool(d.history and not d.history[-1].made)
            base = 0.94 - max(0.0, d.weight_kg - 240.0) * 0.011
            if last_miss:
                base -= 0.14
            probs.append(float(np.clip(base, 0.05, 0.99)))
        return probs

    tree = build_lift_tree(menu, score)
    h1 = (Attempt(240.0, True),)
    for gamma in (0.0, 0.05):
        for miss_tax in (0.0, 3.0):
            obj = Objective(
                banked_kg=400.0,
                bombout_penalty_kg=500.0,
                risk_aversion=gamma,
                miss_tax_kg=miss_tax,
                utility_reference_kg=240.0 if gamma > 0 else 0.0,
            )
            _assert_plans_equal(tree.solve(obj), tree._solve_recursive(obj))
            _assert_plans_equal(tree.solve(obj, h1), tree._solve_recursive(obj, h1))

    uncapped_tree = build_lift_tree(LoadMenu(240.0, 290.0, repeat_only_after_miss=True), score)
    pure_ev = uncapped_tree.solve(Objective(banked_kg=400.0), h1).chosen.weight_kg
    cautious = uncapped_tree.solve(
        Objective(banked_kg=400.0, risk_aversion=0.05, miss_tax_kg=5.0, utility_reference_kg=240.0),
        h1,
    ).chosen.weight_kg
    assert cautious is not None and pure_ev is not None
    assert cautious < pure_ev

    # Unlocked opener with risk_aversion > 0 still responds cleanly to bombout_penalty_kg
    gentle_tree = build_lift_tree(
        LoadMenu(240.0, 270.0, repeat_only_after_miss=True),
        lambda decs: [
            float(np.clip(0.95 - (d.weight_kg - 240.0) * 0.004, 0.05, 0.99)) for d in decs
        ],
    )
    no_pen_obj = Objective(
        bombout_penalty_kg=0.0, risk_aversion=0.05, miss_tax_kg=3.0, utility_reference_kg=240.0
    )
    high_pen_obj = Objective(
        bombout_penalty_kg=1500.0,
        risk_aversion=0.05,
        miss_tax_kg=3.0,
        utility_reference_kg=240.0,
    )
    no_pen_plan = gentle_tree.solve(no_pen_obj)
    high_pen_plan = gentle_tree.solve(high_pen_obj)
    _assert_plans_equal(no_pen_plan, gentle_tree._solve_recursive(no_pen_obj))
    _assert_plans_equal(high_pen_plan, gentle_tree._solve_recursive(high_pen_obj))
    assert no_pen_plan.chosen.weight_kg is not None and high_pen_plan.chosen.weight_kg is not None
    assert no_pen_plan.chosen.weight_kg > high_pen_plan.chosen.weight_kg


def test_predict_anchored_smooth_is_menu_independent() -> None:
    """Off-grid chip probabilities do not depend on what other loads appear in the menu."""

    class _StepBase:
        def predict(self, frame: pl.DataFrame) -> np.ndarray:
            w = frame["weight_kg"].to_numpy()
            return np.where(w < 201.0, 0.60, 0.45)

    class _SmoothModel:
        def predict(self, frame: pl.DataFrame) -> np.ndarray:
            w = frame["weight_kg"].to_numpy()
            return 1.0 / (1.0 + np.exp((w - 198.0) / 7.5))

    scorer = SparseMonotoneScorer(
        base_model=_StepBase(),
        smooth_model=_SmoothModel(),
        smooth_alpha=0.02,
    )
    base_state = {
        "attempt_num": [3],
        "lift": ["bench"],
        "weight_kg": [200.0],
        "made": [0],
    }

    for prev_w, prev_m, target_chip, menu in [
        (None, None, 201.5, [195.0, 197.5, 200.0, 201.5, 202.5, 205.0, 210.0]),
        (197.5, 1, 201.5, [200.0, 201.5, 202.5, 205.0, 210.0]),
        (346.5, 1, 347.0, [347.0, 350.0, 352.5, 355.0]),
    ]:
        row = pl.DataFrame(
            {
                **base_state,
                "prev_weight_kg": pl.Series([prev_w], dtype=pl.Float64),
                "prev_made": pl.Series([prev_m], dtype=pl.Int64),
            }
        )
        solo = predict_anchored_smooth(row, [target_chip], scorer)[0]
        full = predict_anchored_smooth(row, menu, scorer)
        assert solo == pytest.approx(float(full[menu.index(target_chip)]), abs=1e-12)


def test_risk_utility_stability_for_tiny_and_extreme_gamma() -> None:
    """Risk utility avoids tiny-gamma cancellation and extreme-gamma overflow."""
    menu = LoadMenu(200.0, 220.0, repeat_only_after_miss=True)

    def score(decisions: list[Decision]) -> list[float]:
        return [
            float(np.clip(0.92 - (d.weight_kg - 200.0) * 0.015, 0.1, 0.99)) for d in decisions
        ]

    tree = build_lift_tree(menu, score)

    neutral = tree.solve(Objective(banked_kg=400.0, bombout_penalty_kg=500.0, risk_aversion=0.0))
    tiny_obj = Objective(
        banked_kg=400.0,
        bombout_penalty_kg=500.0,
        risk_aversion=1e-12,
        utility_reference_kg=300.0,
    )
    tiny_plan = tree.solve(tiny_obj)
    _assert_plans_equal(tiny_plan, tree._solve_recursive(tiny_obj))
    _assert_plans_equal(tiny_plan, neutral)

    extreme_obj = Objective(
        banked_kg=400.0,
        bombout_penalty_kg=500.0,
        risk_aversion=5.0,
        utility_reference_kg=400.0,
    )
    extreme_plan = tree.solve(extreme_obj)
    _assert_plans_equal(extreme_plan, tree._solve_recursive(extreme_obj))
    assert all(np.isfinite(opt.value.expected_total_kg) for opt in extreme_plan.alternatives)

    h1 = (Attempt(200.0, True),)
    extreme_after_make = tree.solve(extreme_obj, h1)
    _assert_plans_equal(extreme_after_make, tree._solve_recursive(extreme_obj, h1))
    assert all(
        np.isfinite(opt.value.expected_total_kg) for opt in extreme_after_make.alternatives
    )

"""Check exact lift values on small trees and replayed scoring states."""

from collections.abc import Sequence

import numpy as np
import polars as pl
import pytest

from attempt_lab.planning.lift import Attempt, Decision, LoadMenu, Objective, build_lift_tree
from attempt_lab.planning.lightgbm import score_lift_decisions
from attempt_lab.planning.loads import RecordEligibility, RecordRule


def test_three_attempts_combine_make_and_repeat_after_miss() -> None:
    tree = build_lift_tree(LoadMenu(100, 100), lambda rows: [0.5] * len(rows))
    plan = tree.solve(Objective(banked_kg=400, target_total_kg=500))

    assert plan.chosen.weight_kg == 100
    assert plan.chosen.value.expected_total_kg == pytest.approx(437.5)
    assert plan.chosen.value.bombout_probability == pytest.approx(0.125)
    assert plan.chosen.value.target_probability == pytest.approx(0.875)
    made = tree.solve(Objective(banked_kg=400), (Attempt(100, True),)).chosen
    assert made.weight_kg is None
    assert made.value.expected_total_kg == 500


def test_target_total_can_favor_a_higher_third_than_expected_kilos() -> None:
    history = (Attempt(90, True), Attempt(95, True))

    def score(decisions: Sequence[Decision]) -> list[float]:
        return [0.95 if decision.weight_kg == 100 else 0.55 for decision in decisions]

    tree = build_lift_tree(LoadMenu(100, 102.5), score, history=history)
    assert tree.solve(Objective(banked_kg=400), history).chosen.weight_kg == 100
    qualifying = tree.solve(Objective(banked_kg=400, target_total_kg=502.5), history).chosen
    assert qualifying.weight_kg == 102.5
    assert qualifying.value.target_probability == 0.55


def test_bombout_penalty_changes_choice_when_nothing_is_banked() -> None:
    history = (Attempt(100, False), Attempt(100, False))
    tree = build_lift_tree(
        LoadMenu(100, 102.5),
        lambda rows: [0.51 if row.weight_kg == 100 else 0.505 for row in rows],
        history=history,
    )
    assert tree.solve(Objective(), history).chosen.weight_kg == 102.5
    assert tree.solve(Objective(bombout_penalty_kg=200), history).chosen.weight_kg == 100


def test_off_grid_loads_require_verified_eligibility_and_follow_the_updated_record() -> None:
    first = (Attempt(180, True),)
    for status in (RecordEligibility.UNKNOWN, RecordEligibility.INELIGIBLE):
        assert LoadMenu(197.5, 200, RecordRule(status, 197)).candidates(first) == (197.5, 200)

    eligible = LoadMenu(197.5, 200, RecordRule(RecordEligibility.ELIGIBLE, 197))
    assert eligible.candidates(first) == (197.5, 198, 198.5, 199, 199.5, 200)
    assert eligible.candidates((*first, Attempt(198.5, True))) == (199, 199.5, 200)
    assert eligible.candidates((*first, Attempt(198.5, False))) == (198.5, 199, 199.5, 200)


def test_round_bounds_lock_the_opener_without_relaxing_later_loading_rules() -> None:
    menu = LoadMenu(100, 110, round_bounds_kg=((105, 105), (100, 110), (100, 110)))
    assert menu.candidates(()) == (105,)
    assert menu.candidates((Attempt(105, True),)) == (107.5, 110)
    assert menu.candidates((Attempt(105, False),)) == (105, 107.5, 110)


def test_lightgbm_branch_context_uses_weights_and_results_from_that_history() -> None:
    class FakeModel:
        def predict(self, frame: pl.DataFrame) -> np.ndarray:
            assert frame["attempt_num"].to_list() == [1, 2, 3]
            assert frame["prev_weight_kg"].to_list() == [None, 100, 110]
            assert frame["prev_made"].to_list() == [None, 1, 0]
            assert frame["opener_weight_kg"].to_list() == [None, None, 100]
            assert frame["opener_made"].to_list() == [None, None, 1]
            assert frame["prior_makes_this_lift"].to_list() == [None, 1, 1]
            assert frame["squat_makes_count"].to_list() == [2, 2, 2]
            assert "made" not in frame.columns
            return np.array([0.9, 0.7, 0.6])

    context = pl.DataFrame({"squat_makes_count": [2], "made": [1], "prev_made": [0]})
    decisions = [
        Decision((), 100),
        Decision((Attempt(100, True),), 110),
        Decision((Attempt(100, True), Attempt(110, False)), 110),
    ]
    np.testing.assert_array_equal(
        score_lift_decisions(FakeModel(), context, decisions), [0.9, 0.7, 0.6]
    )

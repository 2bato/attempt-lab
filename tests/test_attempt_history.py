"""Regression checks for the timing of meet-day features."""

import polars as pl
import pytest

from attempt_lab.eval.attempt_context import select_context_model
from attempt_lab.eval.attempt_history import (
    COMPLETED_LIFT_FEATURES,
    attach_completed_lifts,
    attach_same_lift_history,
)


def _meet_attempts() -> pl.LazyFrame:
    return pl.DataFrame(
        {
            "meet_entry_id": [1] * 9,
            "lift": ["squat"] * 3 + ["bench"] * 3 + ["deadlift"] * 3,
            "attempt_num": [1, 2, 3] * 3,
            "weight_kg": [195.0, 205.0, 210.0, 120.0, None, 125.0, 230.0, 240.0, 250.0],
            "strength_mean_kg": [200.0] * 3 + [130.0] * 3 + [250.0] * 3,
            "is_taken": [True, True, True, True, False, True, True, True, True],
            "made": [1, 0, 1, 0, None, 0, 1, 1, 1],
            "prev_made": [None, 1, 0, None, 0, None, None, 1, 1],
        }
    ).lazy()


def test_same_lift_history_uses_all_earlier_results_and_keeps_unknowns() -> None:
    history = attach_same_lift_history(_meet_attempts()).collect()
    assert history["prior_makes_this_lift"].to_list() == [None, 1, 1, None, 0, 0, None, 1, 2]
    assert history["opener_made"].to_list() == [None, None, 1, None, None, 0, None, None, 1]


def test_completed_lifts_exclude_the_current_and_later_lifts() -> None:
    history = attach_completed_lifts(_meet_attempts()).collect()
    squat = history.filter(pl.col("lift") == "squat")
    assert squat.select(*COMPLETED_LIFT_FEATURES).rows() == [(None, None, None, None)] * 3
    bench = history.filter(pl.col("lift") == "bench")
    assert bench["squat_best_over_prior"].to_list() == pytest.approx([1.05] * 3)
    assert bench["squat_makes_count"].to_list() == [2] * 3
    assert bench["bench_makes_count"].is_null().all()
    deadlift = history.filter(pl.col("lift") == "deadlift")
    assert deadlift["bench_best_over_prior"].is_null().all()
    assert deadlift["bench_makes_count"].to_list() == [0] * 3


def test_context_selection_uses_raw_validation_loss_and_prefers_the_simpler_model_on_ties() -> None:
    results = {
        name: {
            "raw": {
                "splits": {
                    "val": {"observed": {"log_loss": val}},
                    "test": {"observed": {"log_loss": test}},
                }
            }
        }
        for name, val, test in [
            ("baseline", 0.44, 0.30),
            ("same_lift", 0.43, 0.42),
            ("completed_lifts", 0.43, 0.31),
        ]
    }
    assert select_context_model(results) == "same_lift"

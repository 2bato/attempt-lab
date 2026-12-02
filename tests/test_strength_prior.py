"""Regression tests for causality and attempt handling in strength priors."""

from datetime import date

import polars as pl

from attempt_lab.config import LIFT_COLUMN_PREFIX
from attempt_lab.models.strength import add_lift_history, lift_outcomes


def test_lift_history_excludes_same_day_and_future_results() -> None:
    outcomes = pl.DataFrame(
        {
            "meet_entry_id": [1, 2, 3, 4, 5, 6, 7],
            "Name": ["A", "A", "A", "A", "A", "A", "B"],
            "lift": ["squat", "squat", "squat", "squat", "squat", "bench", "squat"],
            "Date": [date(2024, 2, 1)] * 2 + [date(2024, 1, 1)] + [date(2025, 1, 1)] * 4,
            "best_kg": [200.0, 205.0, 190.0, 220.0, None, 110.0, 180.0],
        }
    )
    history = add_lift_history(outcomes).sort("meet_entry_id")
    assert history["last_best_kg"].to_list() == [190.0, 190.0, None, 205.0, 205.0, None, None]
    assert history["gap_days"].to_list() == [31, 31, None, 335, 335, None, None]


def test_targets_keep_fractional_makes_and_distinguish_misses_from_missing() -> None:
    meets = pl.DataFrame(
        {
            "meet_entry_id": [1],
            "Name": ["A"],
            "Date": [date(2024, 1, 1)],
            "split": ["val"],
            "Sex": ["F"],
            **{
                f"{prefix}{number}Kg": [None]
                for prefix in LIFT_COLUMN_PREFIX.values()
                for number in (1, 2, 3)
            },
            "Squat1Kg": [200.0],
            "Squat2Kg": [201.0],
            "Squat3Kg": [-205.0],
            "Squat4Kg": [210.0],
            "Bench1Kg": [-100.0],
            "Deadlift1Kg": [0.0],
        }
    )
    observed = lift_outcomes(meets.lazy()).collect().select("lift", "best_kg", "took_attempt")
    assert observed.rows() == [
        ("squat", 201.0, True),
        ("bench", None, True),
        ("deadlift", None, False),
    ]

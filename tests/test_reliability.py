"""Check that difficulty estimates and lifter histories respect the prediction date."""

from datetime import date

import polars as pl
import pytest

from attempt_lab.models.longitudinal import HISTORY_HALF_LIFE_DAYS
from attempt_lab.models.reliability import (
    DIFFICULTY_PSEUDO_ATTEMPTS,
    RELIABILITY_PSEUDO_ATTEMPTS,
    attach_reliability,
    historical_attempt_residuals,
)


def test_expected_makes_use_earlier_training_dates_and_exclude_cold_attempts() -> None:
    day_one = date(2023, 1, 1)
    cutoff = date(2023, 1, 2)
    rows = pl.DataFrame(
        {
            "Name": ["A", "B", "C", "A", "A", "A", "A"],
            "lift": ["deadlift"] * 7,
            "Date": [day_one] * 3 + [cutoff] * 2 + [date(2024, 1, 1), date(2025, 1, 1)],
            "attempt_num": [1, 1, 1, 1, 2, 1, 1],
            "made": [1, 0, 1, 0, 1, 1, 1],
            "prev_made": [None, None, None, None, 0, None, None],
            "weight_kg": [90.0, 110.0, 90.0, 90.0, 92.5, 90.0, 90.0],
            "last_best_kg": [100.0, 100.0, None, 100.0, 100.0, 100.0, 100.0],
        }
    )
    scored = (
        historical_attempt_residuals(rows.reverse().lazy(), training_end=cutoff)
        .collect()
        .sort("Date")
    )
    assert scored["Date"].to_list() == [cutoff, date(2024, 1, 1), date(2025, 1, 1)]
    pseudo = DIFFICULTY_PSEUDO_ATTEMPTS
    assert scored["expected_make"].to_list() == pytest.approx(
        [
            (1 + pseudo / 2) / (1 + pseudo),
            (1 + pseudo / 3) / (2 + pseudo),
            (1 + pseudo / 3) / (2 + pseudo),
        ]
    )


def test_reliability_keeps_same_day_results_out_and_shrinks_stale_evidence() -> None:
    earlier = date(2023, 1, 1)
    later = date(2024, 1, 1)
    history = pl.DataFrame(
        {
            "Name": ["A", "A", "A", "B"],
            "lift": ["deadlift"] * 4,
            "Date": [earlier, earlier, later, earlier],
            "attempt_num": [1, 2, 1, 1],
            "made": [1, 0, 0, 0],
            "expected_make": [0.7, 0.6, 0.9, 0.95],
        }
    ).lazy()
    states = pl.DataFrame(
        {
            "Name": ["A", "A", "A", "A"],
            "lift": ["deadlift", "deadlift", "deadlift", "squat"],
            "Date": [earlier, later, later, later],
            "weight_kg": [90.0, 100.0, 105.0, 100.0],
        }
    ).lazy()
    adjusted = attach_reliability(states, history).collect()
    decay = 2 ** (-(later - earlier).days / HISTORY_HALF_LIFE_DAYS)
    prior = RELIABILITY_PSEUDO_ATTEMPTS
    assert adjusted["history_makes_above_expected"].to_list() == pytest.approx(
        [0, -0.3 * decay / (2 * decay + prior), -0.3 * decay / (2 * decay + prior), 0]
    )
    assert adjusted["history_opener_makes_above_expected"].to_list() == pytest.approx(
        [0, 0.3 * decay / (decay + prior), 0.3 * decay / (decay + prior), 0]
    )
    assert adjusted["history_second_makes_above_expected"].to_list() == pytest.approx(
        [0, -0.6 * decay / (decay + prior), -0.6 * decay / (decay + prior), 0]
    )
    assert adjusted["history_third_makes_above_expected"].to_list() == [0, 0, 0, 0]

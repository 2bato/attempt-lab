"""Regression tests for causal cold-start bodyweight adjustments."""

from datetime import date

import polars as pl
import pytest

from attempt_lab.eval.cold_bodyweight import PRIOR_VARIANT, bodyweight_context
from attempt_lab.models import cold_bodyweight
from attempt_lab.models.cold_bodyweight import (
    BODYWEIGHT_MEAN_COLUMN,
    add_cold_start_bodyweight_prior,
)
from attempt_lab.models.cold_start import AGE_MEAN_COLUMN


def test_bodyweight_prior_uses_only_earlier_cold_start_bests(monkeypatch) -> None:
    monkeypatch.setattr(cold_bodyweight, "MIN_WEIGHTED_AGE_SUPPORT", 2.0)
    anchor = 2 * (70 * 90) ** 0.5
    priors = pl.DataFrame(
        {
            "meet_entry_id": list(range(8)),
            "lift": ["squat"] * 8,
            "Sex": ["F"] * 8,
            "Date": [date(2023, 3, 1)] * 2 + [date(2024, 3, 1)] + [date(2025, 3, 1)] * 5,
            "gap_days": [None] * 7 + [100],
            "age_at_meet": [25.0] * 5 + [None, 25.0, 25.0],
            "BodyweightKg": [70.0, 90.0, 100.0, 100.0, None, 100.0, 200.0, 100.0],
            "best_kg": [140.0, 180.0, 500.0, None, None, None, None, None],
            AGE_MEAN_COLUMN: [anchor] * 7 + [190.0],
        }
    )
    result = add_cold_start_bodyweight_prior(priors)
    assert result[BODYWEIGHT_MEAN_COLUMN].to_list() == pytest.approx(
        [anchor, anchor, 200.0, 200.0, anchor, anchor, anchor, 190.0]
    )


def test_attempt_context_uses_adjusted_priors_only_for_matching_cold_lifts() -> None:
    contexts = pl.DataFrame(
        {
            "meet_entry_id": [1, 1, 2],
            "lift": ["squat", "bench", "squat"],
            "without_return_age": [150.0, 100.0, 160.0],
            "strength_sd_kg": [20.0, 15.0, 25.0],
        }
    )
    cold = pl.DataFrame({"meet_entry_id": [1], "lift": ["squat"], BODYWEIGHT_MEAN_COLUMN: [170.0]})
    result = bodyweight_context(contexts, cold, "without_return_age")
    assert result.select(PRIOR_VARIANT, "strength_sd_kg").rows() == [
        (170.0, 20.0),
        (100.0, 15.0),
        (160.0, 25.0),
    ]

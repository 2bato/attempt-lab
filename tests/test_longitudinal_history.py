"""Check historical features at the prediction date."""

from datetime import date
from math import log

import polars as pl
import pytest

from attempt_lab.models.longitudinal import HISTORY_FEATURES, attach_longitudinal_history
from attempt_lab.models.strength import DAYS_PER_YEAR


def test_longitudinal_history_uses_earlier_dates_and_keeps_misses() -> None:
    attempts = pl.DataFrame(
        {
            "id": range(8),
            "Name": ["A"] * 7 + ["B"],
            "lift": ["squat"] * 6 + ["bench", "squat"],
            "Date": [
                date(2021, 1, 1),
                date(2022, 1, 1),
                date(2022, 1, 1),
                date(2023, 1, 1),
                date(2023, 7, 1),
                date(2024, 1, 1),
                date(2024, 1, 1),
                date(2024, 1, 1),
            ],
            "attempt_num": [1, 1, 2, 1, 1, 1, 1, 1],
            "weight_kg": [80.0, 95.0, 100.0, 125.0, 120.0, 500.0, 80.0, 200.0],
            "is_taken": [True] * 8,
            "made": [1, 1, 1, 1, 0, 1, 1, 1],
        }
    )
    history = attach_longitudinal_history(attempts.reverse().lazy()).collect().sort("id")
    assert history["history_best_count"].to_list() == [0, 1, 1, 2, 3, 3, 0, 0]
    assert history["history_typical_best_kg"][1] == pytest.approx(80.0)
    assert history["history_typical_best_kg"][2] == pytest.approx(80.0)
    assert history["history_log_best_slope"][1] is None

    final = history.row(5, named=True)
    strength_weights = [2 ** (-days / DAYS_PER_YEAR) for days in (730, 365, 0)]
    expected = sum(w * log(kg) for w, kg in zip(strength_weights, (80, 100, 125), strict=True))
    assert log(final["history_typical_best_kg"]) == pytest.approx(expected / sum(strength_weights))
    assert final["history_log_best_slope"] == pytest.approx(log(1.25) * DAYS_PER_YEAR / 365)
    miss_weight = 2 ** (181 / DAYS_PER_YEAR)
    assert final["history_opener_make_rate"] == pytest.approx(
        sum(strength_weights) / (sum(strength_weights) + miss_weight)
    )
    assert final["history_second_make_rate"] == 1
    assert final["history_third_make_rate"] is None

    truncated = attach_longitudinal_history(attempts.filter(pl.col("id") < 5).lazy())
    assert (
        truncated.collect()
        .sort("id")
        .select(*HISTORY_FEATURES)
        .equals(history.head(5).select(*HISTORY_FEATURES))
    )

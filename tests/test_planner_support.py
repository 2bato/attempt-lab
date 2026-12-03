"""Keep observed choice support distinct from success probability."""

import numpy as np
import polars as pl

from attempt_lab.planning.support import OpenerSupport, candidate_support


def _openers() -> OpenerSupport:
    sample = pl.DataFrame(
        {
            "lift": ["deadlift"] * 2000,
            "Sex": ["M"] * 2000,
            "strength_mean_kg": [100.0] * 2000,
            "weight_kg": [100.0] * 1500 + [110.0] * 500,
        }
    )
    return OpenerSupport.fit(sample)


def test_opener_upper_tail_counts_ties_and_flags_unknown_groups() -> None:
    frame = pl.DataFrame(
        {
            "lift": ["deadlift"] * 4,
            "Sex": ["M", "M", "M", "F"],
            "strength_mean_kg": [100.0] * 4,
            "weight_kg": [100.0, 110.0, 112.5, 100.0],
        }
    )
    np.testing.assert_array_equal(_openers().upper_tail(frame), [1.0, 0.25, 0.0, np.nan])


def test_only_later_attempts_use_their_exact_historical_jump_band() -> None:
    class Choice:
        def predict(self, rows: pl.DataFrame) -> np.ndarray:
            assert rows["attempt_num"].to_list() == [3]
            return np.array([[0.0, 0.17, 0.25, 0.33, 0.25]])

    rows = pl.DataFrame(
        {
            "lift": ["deadlift"] * 2,
            "Sex": ["M"] * 2,
            "strength_mean_kg": [100.0] * 2,
            "weight_kg": [110.0, 107.5],
            "attempt_num": [1, 3],
            "prev_weight_kg": [None, 100],
            "prev_made": [None, 1],
        }
    )
    np.testing.assert_array_equal(candidate_support(rows, _openers(), Choice()), [0.25, 0.33])

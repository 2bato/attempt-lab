"""Regression tests for load features and monotone calibration."""

from datetime import date

import numpy as np
import polars as pl
import pytest

from attempt_lab.eval.attempt_backtest import _assert_matching_meets, _strength_contexts
from attempt_lab.eval.attempt_calibration import select_calibration
from attempt_lab.models.monotonic import (
    FEATURE_CONSTRAINTS,
    PROBABILITY_FLOOR,
    IsotonicCalibration,
    MonotonicAttemptModel,
    attempt_features,
    fit_slot_calibrations,
)


def test_candidate_load_only_increases_constrained_inputs() -> None:
    frame = pl.DataFrame(
        {
            "weight_kg": [200.0, 200.5, 205.0],
            "strength_mean_kg": [200.0] * 3,
            "strength_sd_kg": [10.0] * 3,
            "prev_weight_kg": [197.5] * 3,
            "prev_made": [1] * 3,
            "attempt_num": [2] * 3,
            "lift": ["squat"] * 3,
        }
    )
    features = attempt_features(frame)
    assert features.columns == list(FEATURE_CONSTRAINTS)
    for name, constraint in FEATURE_CONSTRAINTS.items():
        differences = np.diff(features[name].to_numpy())
        assert np.all(differences > 0) if constraint == -1 else np.all(differences == 0)

    with pytest.raises(ValueError, match="positive strength"):
        attempt_features(frame.with_columns(pl.lit(0.0).alias("strength_sd_kg")))


def test_isotonic_calibration_weights_ties_and_remains_monotone() -> None:
    fitted = IsotonicCalibration.fit(np.array([0.1, 0.3, 0.3, 0.4, 0.8]), np.array([0, 1, 1, 0, 1]))
    assert fitted.predict(np.array([0.0, 0.3, 0.4, 1.0])) == pytest.approx(
        [PROBABILITY_FLOOR, 2 / 3, 2 / 3, 1 - PROBABILITY_FLOOR]
    )
    assert np.all(np.diff(fitted.predict(np.linspace(0, 1, 1001))) >= 0)


def test_slot_calibration_preserves_load_order_and_uses_pooled_fallback() -> None:
    scored = pl.DataFrame(
        {
            "lift": ["bench"] * 4 + ["deadlift"] * 2,
            "attempt_num": [3] * 4 + [1] * 2,
            "raw_probability": [0.3, 0.3, 0.8, 0.8, 0.3, 0.8],
            "made": [0, 1, 1, 1, 1, 1],
        }
    )
    maps = fit_slot_calibrations(scored)
    assert list(maps) == [("bench", 3)]
    pooled = IsotonicCalibration(np.array([0.3, 0.8]), np.array([0.4, 0.85]))
    model = MonotonicAttemptModel(None, pooled, maps)
    state = pl.DataFrame({"lift": ["bench"] * 2 + ["deadlift"] * 2, "attempt_num": [3, 3, 1, 3]})
    p = model.calibrate(state, np.array([0.8, 0.3, 0.8, 0.3]))
    assert p == pytest.approx([1 - PROBABILITY_FLOOR, 0.5, 0.85, 0.4])


def test_calibration_selection_uses_overall_log_loss_and_prefers_pooled_on_ties() -> None:
    late = {
        "by_slot": {"overall": {"log_loss": 0.44, "ece": 0.01}},
        "pooled": {"overall": {"log_loss": 0.44, "ece": 0.02}},
    }
    assert select_calibration(late) == "pooled"
    late["by_slot"]["overall"]["log_loss"] = 0.43
    assert select_calibration(late) == "by_slot"


def test_strength_contexts_change_only_the_returning_age_adjustment() -> None:
    priors = pl.DataFrame(
        {
            "meet_entry_id": [1, 2, 3, 4],
            "lift": ["squat"] * 4,
            "gap_days": [None, 50, 90, 300],
            "bodyweight_ratio": [None, 1.1, 0.9, 1.3],
            "prior_mean_kg": [100.0] * 4,
            "cold_start_age_mean_kg": [115.0, 100.0, 100.0, 100.0],
            "directional_mean_kg": [100.0, 110.0, 90.0, 100.0],
            "gap_sd_kg": [15.0] * 4,
            "return_age_factor": [1.0, 1.1, 0.9, 1.05],
        }
    )
    policy = {
        "bodyweight_by_direction": {"heavier": "directional_bodyweight", "lighter": "gap_aware"},
        "cold_start_model": "cold_start_age",
    }
    contexts = _strength_contexts(priors, policy)
    assert contexts["without_return_age"].to_list() == [115, 110, 100, 100]
    assert contexts["with_return_age"].to_list() == pytest.approx([115, 121, 90, 105])
    assert contexts["strength_sd_kg"].to_list() == [15.0] * 4


def test_attempt_join_rejects_meet_ids_from_a_different_snapshot(tmp_path) -> None:
    attempts = pl.DataFrame(
        {
            "meet_entry_id": [1, 1],
            "Name": ["Lifter A"] * 2,
            "Date": [date(2024, 1, 1)] * 2,
            "split": ["val"] * 2,
        }
    )
    path = tmp_path / "meets.parquet"
    attempts.unique().write_parquet(path)
    _assert_matching_meets(attempts.lazy(), path)
    attempts.unique().with_columns(pl.lit("Lifter B").alias("Name")).write_parquet(path)
    with pytest.raises(ValueError, match="different ETL builds"):
        _assert_matching_meets(attempts.lazy(), path)

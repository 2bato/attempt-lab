"""Regression tests for load features and monotone calibration."""

import numpy as np
import polars as pl
import pytest

from attempt_lab.models.monotonic import (
    FEATURE_CONSTRAINTS,
    PROBABILITY_FLOOR,
    IsotonicCalibration,
    attempt_features,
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
    fitted = IsotonicCalibration.fit(
        np.array([0.1, 0.3, 0.3, 0.4, 0.8]), np.array([0, 1, 1, 0, 1])
    )
    assert fitted.predict(np.array([0.0, 0.3, 0.4, 1.0])) == pytest.approx(
        [PROBABILITY_FLOOR, 2 / 3, 2 / 3, 1 - PROBABILITY_FLOOR]
    )
    assert np.all(np.diff(fitted.predict(np.linspace(0, 1, 1001))) >= 0)

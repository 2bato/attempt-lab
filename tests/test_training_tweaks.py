"""Check that the two training weight policies remain independent."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from attempt_lab.config import TRAIN_END_DATE
from attempt_lab.eval.training_tweaks import RECENCY_HALF_LIFE_YEARS, training_weights
from attempt_lab.models.monotonic import fit_attempt_model
from attempt_lab.models.strength import DAYS_PER_YEAR


def test_target_and_recency_weights_are_separate_and_normalized() -> None:
    cutoff = date.fromisoformat(TRAIN_END_DATE)
    earlier = cutoff - timedelta(days=round(RECENCY_HALF_LIFE_YEARS * DAYS_PER_YEAR))
    frame = pl.DataFrame(
        {
            "Date": [cutoff, cutoff, earlier, earlier, cutoff, earlier],
            "lift": ["deadlift"] * 5 + ["squat"],
            "attempt_num": [3, 3, 2, 3, 3, 3],
            "jump_pct": [0.01, 0.025, 0.02, 0.03, 0.0, 0.02],
            "prev_made": [1, 0, 1, 1, 0, 1],
        }
    )
    target = training_weights(frame, "small-jump").to_numpy()
    np.testing.assert_allclose(target / target[2], [2, 2, 1, 1, 1, 1])
    recency = training_weights(frame, "recency").to_numpy()
    np.testing.assert_allclose(recency / recency[0], [1, 1, 0.5, 0.5, 1, 0.5], rtol=0.001)
    assert target.mean() == pytest.approx(1)
    assert recency.mean() == pytest.approx(1)


def test_training_weights_move_the_raw_fit_and_keep_calibration_unweighted() -> None:
    pytest.importorskip("lightgbm")
    n = 600
    made = [0, 1] * (n // 2)
    frame = pl.DataFrame(
        {
            "made": made,
            "weight_kg": [200.0] * n,
            "strength_mean_kg": [200.0] * n,
            "strength_sd_kg": [15.0] * n,
            "prev_weight_kg": [190.0] * n,
            "prev_made": [1] * n,
            "attempt_num": [2] * n,
            "lift": ["deadlift"] * n,
            "training_weight": [1.0, 2.0] * (n // 2),
        }
    )
    validation = frame.drop("training_weight")
    model = fit_attempt_model(
        frame, validation, boosting_rounds=1, training_weight_column="training_weight"
    )
    assert model.predict_raw(validation).mean() == pytest.approx(2 / 3)
    assert model.predict(validation).mean() == pytest.approx(0.5)

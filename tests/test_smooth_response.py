"""Regression checks for explicit, state-dependent load slopes."""

import numpy as np
import polars as pl
import pytest
from scipy.special import expit

from attempt_lab.models.smooth_response import SmoothAttemptModel, fit_smooth_attempt_model


def _training_attempts(seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    count = 3_000
    previous_made = rng.integers(0, 2, count)
    prior = 200.0
    spread = 20.0
    load = rng.uniform(160, 240, count)
    recent_strength = rng.integers(0, 2, count)
    logits = (
        0.6 * previous_made
        + 0.7 * recent_strength
        - (0.7 + 0.9 * previous_made) * (load - prior) / spread
    )
    return pl.DataFrame(
        {
            "lift": ["deadlift"] * count,
            "attempt_num": [3] * count,
            "prev_made": previous_made,
            "weight_kg": load,
            "strength_mean_kg": [prior] * count,
            "strength_sd_kg": [spread] * count,
            "recent_strength": recent_strength,
            "made": (rng.random(count) < expit(logits)).astype(np.int8),
        }
    )


def test_smooth_response_round_trips_and_has_positive_state_specific_decay() -> None:
    pytest.importorskip("lightgbm")
    model = fit_smooth_attempt_model(
        _training_attempts(17),
        _training_attempts(23),
        state_features=["prev_made", "recent_strength"],
        federation_vocab=(),
        boosting_rounds=20,
    )
    sweep = pl.DataFrame(
        {
            "lift": ["deadlift"] * 9,
            "attempt_num": [3] * 9,
            "prev_made": [None] * 3 + [0] * 3 + [1] * 3,
            "weight_kg": [180.0, 200.0, 220.0] * 3,
            "strength_mean_kg": [200.0] * 9,
            "strength_sd_kg": [20.0] * 9,
            "recent_strength": [1] * 9,
        }
    )
    logits = model.predict_logit(sweep).reshape(3, 3)
    drops = -np.diff(logits, axis=1)
    assert (drops > 0).all()
    assert drops[2, 0] > drops[1, 0]
    np.testing.assert_allclose(drops[:, 0], drops[:, 1])

    probabilities = model.predict(sweep)
    assert (np.diff(probabilities.reshape(3, 3), axis=1) < 0).all()
    reloaded = SmoothAttemptModel.from_dict(model.to_dict())
    np.testing.assert_array_equal(reloaded.predict(sweep), probabilities)


def test_smooth_model_rejects_candidate_load_as_state() -> None:
    pytest.importorskip("lightgbm")
    train = _training_attempts(7)
    with pytest.raises(ValueError, match="load-independent state"):
        fit_smooth_attempt_model(train, train, state_features=["weight_kg"], federation_vocab=())

"""Check chronological state, spline monotonicity, and legal choice support."""

import numpy as np
import polars as pl
import pytest

from attempt_lab.models.readiness import ATTEMPT_ID, READINESS_FEATURES, meet_readiness_features
from attempt_lab.models.smooth_response import SPLINE_KNOTS, _load_basis
from attempt_lab.models.weight_choice import (
    WeightChoiceModel,
    choice_frequency_table,
    fit_weight_choice,
    jump_classes,
    predict_choice_frequency,
)


def test_readiness_updates_across_lifts_and_excludes_current_outcome() -> None:
    attempts = pl.DataFrame(
        {
            "meet_entry_id": [1, 1, 1, 2, 2],
            "lift": ["squat", "bench", "deadlift", "squat", "deadlift"],
            "attempt_num": [1] * 5,
            "made": [1, 0, 0, 0, 1],
        }
    )
    score = attempts.select(*ATTEMPT_ID).with_columns(pl.lit(0.95).alias("expected_make"))
    features = meet_readiness_features(attempts.reverse().lazy(), score.lazy()).collect()

    def estimate(meet: int, lift: str) -> float:
        values = features.filter(pl.col("meet_entry_id") == meet, pl.col("lift") == lift)
        return values[READINESS_FEATURES[0]].item()

    assert estimate(1, "squat") == pytest.approx(0, abs=1e-14)
    assert 0 < estimate(1, "bench") < 0.1
    assert estimate(1, "deadlift") < 0
    assert estimate(2, "deadlift") < 0
    modified = attempts.with_columns(
        pl.when(pl.col("lift") == "deadlift")
        .then(1 - pl.col("made"))
        .otherwise(pl.col("made"))
        .alias("made")
    )
    actual = meet_readiness_features(modified.lazy(), score.lazy()).collect().sort(*ATTEMPT_ID)
    assert actual.equals(features.sort(*ATTEMPT_ID))


def test_spline_basis_allows_distinct_slopes_without_increasing_with_load() -> None:
    loads = np.linspace(-4, 4, 161)
    basis = _load_basis(loads, SPLINE_KNOTS)
    np.testing.assert_allclose(basis.sum(axis=1), -loads, atol=1e-14)
    assert (np.diff(basis, axis=0) <= 1e-12).all()
    logits = basis @ np.array([0.5, 2.5, 1.0])
    drops = -np.diff(logits)
    assert (drops > 0).all()
    assert drops.max() > 3 * drops.min()


def test_choice_model_scores_states_independently_of_the_candidate_weight() -> None:
    pytest.importorskip("lightgbm")
    rows = pl.DataFrame(
        {
            "lift": ["deadlift"] * 9,
            "attempt_num": [3] * 9,
            "prev_made": [0] * 5 + [1] * 4,
            "prev_weight_kg": [200.0] * 9,
            "weight_kg": [200.0, 205.0, 210.0, 220.0, 225.0, 205.0, 210.0, 220.0, 225.0],
            "strength_mean_kg": [215.0] * 9,
            "strength_sd_kg": [10.0] * 9,
        }
    )
    np.testing.assert_array_equal(jump_classes(rows), [0, 1, 2, 3, 4, 1, 2, 3, 4])
    model = fit_weight_choice(
        pl.concat([rows] * 100), state_features=["prev_made"], federation_vocab=()
    )
    probabilities = model.predict(rows)
    changed = rows.with_columns((pl.col("weight_kg") + 25.0).alias("weight_kg"))
    np.testing.assert_array_equal(probabilities, model.predict(changed))
    np.testing.assert_array_equal(
        probabilities, WeightChoiceModel.from_dict(model.to_dict()).predict(rows)
    )
    baseline = predict_choice_frequency(rows, choice_frequency_table(rows))
    for predictions in (probabilities, baseline):
        np.testing.assert_allclose(predictions.sum(axis=1), 1)
        assert (predictions[5:, 0] == 0).all()

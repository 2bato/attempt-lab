"""Regression tests for latent-capacity conditioning and load response."""

import numpy as np
import polars as pl
import pytest
from scipy.special import ndtr

from attempt_lab.models.structural import (
    STATE_COLUMNS,
    CapacityParameters,
    StructuralAttemptModel,
    capacity_probabilities,
)

PARAMETERS = CapacityParameters(1.0, 1.0, 0.05)


def test_openers_have_the_closed_form_gaussian_prediction() -> None:
    state = np.array([[200.0, 15.0, 210.0, np.nan, np.nan, np.nan, np.nan]])
    assert capacity_probabilities(state, PARAMETERS)[0] == pytest.approx(
        ndtr((200 - 210) / np.hypot(15, 10))
    )


def test_makes_and_misses_update_the_prediction_in_opposite_directions() -> None:
    rows = np.array(
        [
            [200.0, 15.0, 205.0, np.nan, np.nan, np.nan, np.nan],
            [200.0, 15.0, 205.0, 200.0, 1.0, np.nan, np.nan],
            [200.0, 15.0, 205.0, 200.0, 0.0, np.nan, np.nan],
            [200.0, 15.0, 205.0, 200.0, 0.0, 195.0, 1.0],
        ]
    )
    initial, made, missed, earlier_make = capacity_probabilities(rows, PARAMETERS)
    assert missed < initial < made
    assert earlier_make > missed
    assert capacity_probabilities(rows, PARAMETERS, update=False) == pytest.approx([initial] * 4)


def test_fixed_history_prediction_is_monotone_and_round_trips() -> None:
    loads = np.arange(200.0, 230.5, 0.5)
    data = np.tile([200.0, 15.0, 200.0, 200.0, 1.0, 195.0, 0.0], (len(loads), 1))
    data[:, 2] = loads
    frame = pl.DataFrame(data, schema=STATE_COLUMNS, orient="row").with_columns(
        pl.lit("squat").alias("lift")
    )
    model = StructuralAttemptModel({"squat": PARAMETERS})
    predictions = model.predict(frame)
    assert (np.diff(predictions) < 0).all()
    assert np.array_equal(
        StructuralAttemptModel.from_dict(model.to_dict()).predict(frame), predictions
    )

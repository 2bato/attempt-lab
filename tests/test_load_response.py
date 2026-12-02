"""Regression checks for the fixed-state structural sensitivity model."""

import numpy as np
import polars as pl
import pytest

from attempt_lab.eval.load_response import _hybrid, anchor_load


def test_anchor_uses_only_fixed_state_information() -> None:
    rows = pl.DataFrame(
        {
            "attempt_num": [1, 1, 2, 2, 3, 3],
            "prev_weight_kg": [None, None, 190.0, 190.0, 200.0, 200.0],
            "prev_made": [None, None, 1, 1, 0, 0],
            "strength_mean_kg": [200.0] * 6,
            "weight_kg": [180.0, 185.0, 195.0, 197.5, 200.0, 205.0],
        }
    )
    assert rows.select(anchor_load()).to_series().to_list() == [
        180.0,
        180.0,
        192.5,
        192.5,
        200.0,
        200.0,
    ]


def test_hybrid_preserves_anchor_probability_and_structural_order() -> None:
    structural = np.array([1.0, 0.6, 0.3, 0.0])
    anchor_structural = np.full(4, 0.6)
    anchor_booster = np.full(4, 0.8)
    probabilities = _hybrid(structural, anchor_structural, anchor_booster)
    assert probabilities[1] == pytest.approx(0.8)
    assert (np.diff(probabilities) < 0).all()
    assert np.isfinite(probabilities).all()

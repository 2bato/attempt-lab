"""Causal Gaussian-weighted statistics over reported ages."""

import numpy as np
import polars as pl
from numpy.typing import NDArray

from attempt_lab.config import TRAIN_END_DATE

AGE_BANDWIDTH_YEARS = 5.0
MIN_WEIGHTED_AGE_SUPPORT = 30.0
LIFT_KEYS = ["meet_entry_id", "lift"]


def age_weighted_totals(
    rows: pl.DataFrame, *quantities: NDArray[np.float64]
) -> tuple[NDArray[np.float64], ...]:
    """Pool each quantity strictly before prediction, omitting incomplete samples."""
    dates = rows["Date"].to_numpy()
    ages, age_index = np.unique(rows["age_at_meet"].to_numpy(), return_inverse=True)
    train_end = np.datetime64(TRAIN_END_DATE)
    eligible = (dates <= train_end) & np.all(np.isfinite(quantities), axis=0)
    train_dates, train_day_index = np.unique(dates[eligible], return_inverse=True)

    # Row zero represents the state before any training date.
    shape = (len(train_dates) + 1, len(ages))
    slots = (train_day_index + 1, age_index[eligible])
    age_distances = (ages[:, None] - ages) / AGE_BANDWIDTH_YEARS
    age_weights = np.exp(-0.5 * age_distances**2)
    cutoff = np.minimum(dates, train_end + np.timedelta64(1, "D"))
    at_prediction = (np.searchsorted(train_dates, cutoff, side="left"), age_index)

    results = []
    for quantity in quantities:
        totals = np.zeros(shape)
        np.add.at(totals, slots, quantity[eligible])
        results.append((np.cumsum(totals, axis=0) @ age_weights)[at_prediction])
    return tuple(results)

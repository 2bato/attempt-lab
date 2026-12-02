"""Age-conditioned estimates for lifts with no prior competition best."""

import numpy as np
import polars as pl
from numpy.typing import NDArray

from attempt_lab.config import TRAIN_END_DATE

AGE_BANDWIDTH_YEARS = 5.0
MIN_WEIGHTED_AGE_SUPPORT = 30.0
AGE_MEAN_COLUMN = "cold_start_age_mean_kg"
LIFT_KEYS = ["meet_entry_id", "lift"]


def _age_weighted_means(rows: pl.DataFrame) -> NDArray[np.float64]:
    dates = rows["Date"].to_numpy()
    bests = rows["best_kg"].to_numpy()
    ages, age_index = np.unique(rows["age_at_meet"].to_numpy(), return_inverse=True)
    train_end = np.datetime64(TRAIN_END_DATE)
    eligible = (dates <= train_end) & np.isfinite(bests)
    train_dates, train_day_index = np.unique(dates[eligible], return_inverse=True)

    # Row zero is the prior before any training observation. Each subsequent row
    # contains one day's training counts and loads by reported age.
    shape = (len(train_dates) + 1, len(ages))
    counts = np.zeros(shape)
    totals = np.zeros(shape)
    slots = (train_day_index + 1, age_index[eligible])
    np.add.at(counts, slots, 1)
    np.add.at(totals, slots, bests[eligible])

    age_distances = (ages[:, None] - ages) / AGE_BANDWIDTH_YEARS
    age_weights = np.exp(-0.5 * age_distances**2)
    # The left insertion index counts training days strictly before prediction.
    cutoff = np.minimum(dates, train_end + np.timedelta64(1, "D"))
    at_prediction = (np.searchsorted(train_dates, cutoff, side="left"), age_index)
    support = (np.cumsum(counts, axis=0) @ age_weights)[at_prediction]
    weighted_total = (np.cumsum(totals, axis=0) @ age_weights)[at_prediction]
    return np.divide(
        weighted_total,
        support,
        out=np.full(rows.height, np.nan),
        where=support >= MIN_WEIGHTED_AGE_SUPPORT,
    )


def add_cold_start_age_prior(priors: pl.DataFrame) -> pl.DataFrame:
    """Smooth earlier first bests by age within sex and lift, with a population fallback."""
    eligible = priors.filter(
        pl.col("last_best_kg").is_null(), pl.col("age_at_meet").is_not_null()
    ).select(*LIFT_KEYS, "Date", "Sex", "age_at_meet", "best_kg")
    if eligible.is_empty():
        return priors.with_columns(pl.col("prior_mean_kg").alias(AGE_MEAN_COLUMN))

    estimates = pl.concat(
        group.select(*LIFT_KEYS).with_columns(
            pl.Series(AGE_MEAN_COLUMN, _age_weighted_means(group), nan_to_null=True)
        )
        for group in eligible.partition_by("Sex", "lift")
    )
    return priors.join(
        estimates, on=LIFT_KEYS, how="left", validate="1:1", maintain_order="left"
    ).with_columns(pl.col(AGE_MEAN_COLUMN).fill_null(pl.col("prior_mean_kg")))

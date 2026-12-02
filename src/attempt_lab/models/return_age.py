"""Estimate age-dependent strength changes between competition bests."""

import numpy as np
import polars as pl
from numpy.typing import NDArray

from attempt_lab.models.age import LIFT_KEYS, MIN_WEIGHTED_AGE_SUPPORT, age_weighted_totals
from attempt_lab.models.strength import DAYS_PER_YEAR

RETURN_AGE_FACTOR = "return_age_factor"
MAX_AGE_GAP_DAYS = 5 * 365
STABLE_WEIGH_IN_RATIO = (0.975, 1.025)
RETURN_AGE_RIDGE = 5.0


def _return_factors(rows: pl.DataFrame) -> NDArray[np.float64]:
    gap = rows["_log_gap"].to_numpy()
    change = rows["_log_change"].to_numpy()
    support, squared_gap, gap_times_change = age_weighted_totals(
        rows, np.ones(rows.height), gap**2, gap * change
    )
    slope = np.divide(
        gap_times_change,
        squared_gap + RETURN_AGE_RIDGE,
        out=np.zeros(rows.height),
        where=support >= MIN_WEIGHTED_AGE_SUPPORT,
    )
    return np.exp(gap * slope)


def add_return_age_factors(priors: pl.DataFrame) -> pl.DataFrame:
    """Fit age and gap effects using earlier lifts at similar weigh-ins."""
    eligible = priors.filter(
        pl.col("age_at_meet").is_not_null(), pl.col("gap_days").is_between(1, MAX_AGE_GAP_DAYS)
    ).select(
        *LIFT_KEYS,
        "Date",
        "Sex",
        "age_at_meet",
        (pl.col("gap_days") / DAYS_PER_YEAR).log1p().alias("_log_gap"),
        pl.when(pl.col("bodyweight_ratio").is_between(*STABLE_WEIGH_IN_RATIO))
        .then((pl.col("best_kg") / pl.col("last_best_kg")).log())
        .alias("_log_change"),
    )
    if eligible.is_empty():
        return priors.with_columns(pl.lit(1.0).alias(RETURN_AGE_FACTOR))

    estimates = pl.concat(
        group.select(*LIFT_KEYS).with_columns(pl.Series(RETURN_AGE_FACTOR, _return_factors(group)))
        for group in eligible.partition_by("Sex", "lift")
    )
    return priors.join(
        estimates, on=LIFT_KEYS, how="left", validate="1:1", maintain_order="left"
    ).with_columns(pl.col(RETURN_AGE_FACTOR).fill_null(1.0))

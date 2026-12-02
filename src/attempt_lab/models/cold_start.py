"""Age-conditioned estimates for lifts with no prior competition best."""

import numpy as np
import polars as pl
from numpy.typing import NDArray

from attempt_lab.models.age import LIFT_KEYS, MIN_WEIGHTED_AGE_SUPPORT, age_weighted_totals

AGE_MEAN_COLUMN = "cold_start_age_mean_kg"


def _age_weighted_means(rows: pl.DataFrame) -> NDArray[np.float64]:
    bests = rows["best_kg"].to_numpy()
    support, weighted_total = age_weighted_totals(rows, np.ones(rows.height), bests)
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

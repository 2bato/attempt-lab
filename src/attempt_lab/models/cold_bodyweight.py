"""Adjust the age-based cold-start prior using the lifter's measured bodyweight."""

import numpy as np
import polars as pl
from numpy.typing import NDArray

from attempt_lab.models.age import LIFT_KEYS, MIN_WEIGHTED_AGE_SUPPORT, age_weighted_totals
from attempt_lab.models.cold_start import AGE_MEAN_COLUMN

BODYWEIGHT_MEAN_COLUMN = "cold_start_bodyweight_mean_kg"
MAX_BODYWEIGHT_Z = 3.0


def _bodyweight_means(rows: pl.DataFrame) -> NDArray[np.float64]:
    weight = rows["BodyweightKg"].log().to_numpy()
    best = rows["best_kg"].log().to_numpy()
    count, sum_x, sum_xx, sum_y, sum_xy = age_weighted_totals(
        rows, np.ones(rows.height), weight, weight**2, best, weight * best
    )
    denominator = np.maximum(count, 1)
    mean_weight = sum_x / denominator
    variance = sum_xx / denominator - mean_weight**2
    covariance = sum_xy / denominator - mean_weight * (sum_y / denominator)
    delta = weight - mean_weight
    supported = (
        (count >= MIN_WEIGHTED_AGE_SUPPORT)
        & (variance > 1e-12)
        & (delta**2 <= MAX_BODYWEIGHT_Z**2 * variance)
    )
    offset = np.divide(covariance * delta, variance, out=np.zeros(rows.height), where=supported)
    prediction = rows[AGE_MEAN_COLUMN].to_numpy() * np.exp(offset)
    return np.where(supported, prediction, np.nan)


def add_cold_start_bodyweight_prior(priors: pl.DataFrame) -> pl.DataFrame:
    """Use measured bodyweight for cold starts with enough nearby training data."""
    weight = pl.col("BodyweightKg")
    eligible = priors.filter(
        pl.col("gap_days").is_null(),
        pl.col("age_at_meet").is_not_null(),
        weight.is_finite() & (weight > 0),
    ).select(*LIFT_KEYS, "Date", "Sex", "age_at_meet", "BodyweightKg", "best_kg", AGE_MEAN_COLUMN)
    if eligible.is_empty():
        return priors.with_columns(pl.col(AGE_MEAN_COLUMN).alias(BODYWEIGHT_MEAN_COLUMN))

    estimates = pl.concat(
        group.select(*LIFT_KEYS).with_columns(
            pl.Series(BODYWEIGHT_MEAN_COLUMN, _bodyweight_means(group), nan_to_null=True)
        )
        for group in eligible.partition_by("Sex", "lift")
    )
    return priors.join(
        estimates, on=LIFT_KEYS, how="left", validate="1:1", maintain_order="left"
    ).with_columns(pl.col(BODYWEIGHT_MEAN_COLUMN).fill_null(pl.col(AGE_MEAN_COLUMN)))

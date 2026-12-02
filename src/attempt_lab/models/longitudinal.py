"""Summarize each lifter's recorded competition history before the meet date."""

import polars as pl

from attempt_lab.models.strength import DAYS_PER_YEAR, LIFTER_LIFT

HISTORY_HALF_LIFE_DAYS = DAYS_PER_YEAR
HISTORY_FEATURES = (
    "history_best_count",
    "history_typical_best_kg",
    "history_log_best_slope",
    "history_opener_make_rate",
    "history_second_make_rate",
    "history_third_make_rate",
)
_SLOT_NAMES = ("opener", "second", "third")


def attach_longitudinal_history(attempts: pl.LazyFrame) -> pl.LazyFrame:
    """Attach prior bests and make rates, using one strength observation per date."""
    weight = pl.col("weight_kg")
    made = pl.col("made")
    past = (
        attempts.filter(pl.col("is_taken"), made.is_in([0, 1]), weight.is_finite(), weight > 0)
        .group_by(*LIFTER_LIFT, "Date")
        .agg(
            weight.filter(made == 1).max().log().alias("_log_best"),
            *(
                made.filter(pl.col("attempt_num") == slot).sum().alias(f"_makes_{slot}")
                for slot in range(1, 4)
            ),
            *(
                (pl.col("attempt_num") == slot).sum().alias(f"_attempts_{slot}")
                for slot in range(1, 4)
            ),
        )
        .sort("Date")
    )
    years = pl.col("Date").dt.epoch("d") / DAYS_PER_YEAR
    log_best = pl.col("_log_best")
    # The common date offset cancels in weighted ratios. Cumulative sums give a
    # one-year half-life without dropping any earlier observation.
    recency_weight = 2.0 ** (pl.col("Date").dt.epoch("d") / HISTORY_HALF_LIFE_DAYS)
    best_weight = pl.when(log_best.is_not_null()).then(recency_weight).otherwise(0)
    totals = {
        "_best_weight": best_weight,
        "_years": best_weight * years,
        "_years_sq": best_weight * years**2,
        "_best": best_weight * log_best.fill_null(0),
        "_years_best": best_weight * years * log_best.fill_null(0),
        "history_best_count": log_best.is_not_null().cast(pl.UInt32),
        **{
            f"_{stat}_{slot}": recency_weight * pl.col(f"_{stat}_{slot}")
            for stat in ("makes", "attempts")
            for slot in range(1, 4)
        },
    }
    past = past.with_columns(
        *(expr.cum_sum().over(LIFTER_LIFT).alias(name) for name, expr in totals.items())
    )
    total_weight = pl.col("_best_weight")
    mean_best = pl.col("_best") / total_weight
    mean_year = pl.col("_years") / total_weight
    year_variance = pl.col("_years_sq") / total_weight - mean_year**2
    covariance = pl.col("_years_best") / total_weight - mean_best * mean_year
    past = past.with_columns(
        pl.when(total_weight > 0).then(mean_best.exp()).alias("history_typical_best_kg"),
        pl.when((pl.col("history_best_count") >= 2) & (year_variance > 1e-9))
        .then(covariance / year_variance)
        .alias("history_log_best_slope"),
        *(
            pl.when(pl.col(f"_attempts_{slot}") > 0)
            .then(pl.col(f"_makes_{slot}") / pl.col(f"_attempts_{slot}"))
            .alias(f"history_{name}_make_rate")
            for slot, name in enumerate(_SLOT_NAMES, 1)
        ),
    ).select(*LIFTER_LIFT, pl.col("Date").alias("_history_date"), *HISTORY_FEATURES)
    return (
        attempts.sort("Date")
        .join_asof(
            past,
            left_on="Date",
            right_on="_history_date",
            by=LIFTER_LIFT,
            allow_exact_matches=False,
            check_sortedness=False,
        )
        .drop("_history_date")
        .with_columns(pl.col("history_best_count").fill_null(0))
    )

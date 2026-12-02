"""Reconstruct evidence available before each attempt in standard SBD order."""

import polars as pl

from attempt_lab.config import LIFTS
from attempt_lab.eval.attempt_backtest import ATTEMPT_KEYS

SAME_LIFT_FEATURES = ("opener_weight_kg", "opener_made", "prior_makes_this_lift")
COMPLETED_LIFT_FEATURES = (
    "squat_best_over_prior",
    "squat_makes_count",
    "bench_best_over_prior",
    "bench_makes_count",
)


def attach_opener_evidence(attempts: pl.LazyFrame) -> pl.LazyFrame:
    """Expose the opener only at attempt three. The ETL already records the previous slot."""
    openers = attempts.filter(
        pl.col("attempt_num") == 1, pl.col("is_taken"), pl.col("made").is_in([0, 1])
    ).select(
        *ATTEMPT_KEYS,
        (pl.col("attempt_num") + 2).alias("attempt_num"),
        pl.col("weight_kg").alias("opener_weight_kg"),
        pl.col("made").alias("opener_made"),
    )
    return attempts.join(openers, on=[*ATTEMPT_KEYS, "attempt_num"], how="left", validate="m:1")


def attach_same_lift_history(attempts: pl.LazyFrame) -> pl.LazyFrame:
    previous = pl.col("prev_made")
    opener = pl.col("opener_made")
    return attach_opener_evidence(attempts).with_columns(
        pl.when(previous.is_not_null() | opener.is_not_null())
        .then(previous.fill_null(0) + opener.fill_null(0))
        .alias("prior_makes_this_lift")
    )


def attach_completed_lifts(attempts: pl.LazyFrame) -> pl.LazyFrame:
    """Expose completed squat and bench results only on subsequent lifts."""
    weight = pl.col("weight_kg")
    taken = pl.col("is_taken") & pl.col("made").is_in([0, 1]) & weight.is_finite() & (weight > 0)
    made = taken & (pl.col("made") == 1)
    summaries = (
        attempts.filter(pl.col("lift").is_in(LIFTS[:-1]))
        .group_by(ATTEMPT_KEYS)
        .agg(
            (weight.filter(made).max() / pl.col("strength_mean_kg").first()).alias(
                "_best_over_prior"
            ),
            pl.when(taken.any()).then(made.sum()).alias("_makes_count"),
        )
    )
    enriched = attempts
    for index, lift in enumerate(LIFTS[:-1]):
        columns = [f"{lift}_best_over_prior", f"{lift}_makes_count"]
        completed = summaries.filter(pl.col("lift") == lift).select(
            "meet_entry_id",
            pl.col("_best_over_prior").alias(columns[0]),
            pl.col("_makes_count").alias(columns[1]),
        )
        enriched = enriched.join(completed, on="meet_entry_id", how="left", validate="m:1")
        enriched = enriched.with_columns(
            pl.when(pl.col("lift").is_in(LIFTS[index + 1 :])).then(pl.col(column)).alias(column)
            for column in columns
        )
    return enriched

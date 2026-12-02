"""Build causal per-lift histories from OpenPowerlifting meet results."""

import polars as pl

from attempt_lab.config import LIFT_COLUMN_PREFIX

MEET_COLUMNS = ["meet_entry_id", "Name", "Date", "split", "Sex"]
LIFTER_LIFT = ["Name", "lift"]


def lift_outcomes(meets: pl.LazyFrame) -> pl.LazyFrame:
    """Describe the first three attempts on each lift, including missing bests."""
    lifts = []
    for lift, prefix in LIFT_COLUMN_PREFIX.items():
        attempts = [pl.col(f"{prefix}{number}Kg") for number in (1, 2, 3)]
        valid = [attempt.is_finite() & (attempt != 0) for attempt in attempts]
        lifts.append(
            meets.select(
                *MEET_COLUMNS,
                pl.lit(lift).alias("lift"),
                pl.max_horizontal(
                    pl.when(taken & (attempt > 0)).then(attempt)
                    for attempt, taken in zip(attempts, valid, strict=True)
                ).alias("best_kg"),
                pl.any_horizontal(expr.fill_null(False) for expr in valid).alias("took_attempt"),
            )
        )
    return pl.concat(lifts)


def add_lift_history(outcomes: pl.DataFrame) -> pl.DataFrame:
    """Attach the best result on the latest strictly earlier successful lift date."""
    # Same-date performances become one history observation for later meets.
    successful_dates = (
        outcomes.filter(pl.col("best_kg").is_not_null())
        .group_by(*LIFTER_LIFT, "Date")
        .agg(pl.col("best_kg").max().alias("last_best_kg"))
        .rename({"Date": "last_best_date"})
        .sort("last_best_date")
    )
    return (
        outcomes.sort("Date")
        .join_asof(
            successful_dates,
            left_on="Date",
            right_on="last_best_date",
            by=LIFTER_LIFT,
            allow_exact_matches=False,
            check_sortedness=False,  # Both date keys are explicitly sorted across all groups.
        )
        .with_columns((pl.col("Date") - pl.col("last_best_date")).dt.total_days().alias("gap_days"))
    )

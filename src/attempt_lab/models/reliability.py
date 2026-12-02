"""Estimate how often lifters make earlier attempts relative to their difficulty."""

from datetime import date, timedelta

import polars as pl

from attempt_lab.config import TRAIN_END_DATE
from attempt_lab.models.longitudinal import HISTORY_HALF_LIFE_DAYS
from attempt_lab.models.strength import LIFTER_LIFT

LOAD_RATIO_BREAKS = (0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20)
DIFFICULTY_TRAIN_END = date.fromisoformat(TRAIN_END_DATE)
DIFFICULTY_PSEUDO_ATTEMPTS = 40
RELIABILITY_PSEUDO_ATTEMPTS = 10
RELIABILITY_FEATURES = (
    "history_makes_above_expected",
    "history_opener_makes_above_expected",
    "history_second_makes_above_expected",
    "history_third_makes_above_expected",
)
_DIFFICULTY_GROUP = ["lift", "attempt_num", "_previous_outcome"]


def _attach_past_counts(
    rows: pl.LazyFrame, groups: list[str], suffix: str, training_end: date
) -> pl.LazyFrame:
    made = f"_makes_{suffix}"
    count = f"_attempts_{suffix}"
    counts = (
        rows.filter(pl.col("Date") <= training_end)
        .group_by(*groups, pl.col("Date").alias("_fit_date"))
        .agg(pl.col("made").sum().alias(made), pl.len().alias(count))
        .sort("_fit_date")
        .with_columns(pl.col(made, count).cum_sum().over(groups))
    )
    return rows.join_asof(
        counts,
        left_on="_fit_before",
        right_on="_fit_date",
        by=groups,
        allow_exact_matches=False,
        check_sortedness=False,
    ).drop("_fit_date")


def historical_attempt_residuals(
    observed: pl.LazyFrame,
    *,
    training_end: date = DIFFICULTY_TRAIN_END,
    include_meet_entry_id: bool = False,
) -> pl.LazyFrame:
    """Score eligible observations against strictly earlier population outcomes."""
    previous_best = pl.col("last_best_kg")
    keys = ["meet_entry_id", *LIFTER_LIFT] if include_meet_entry_id else LIFTER_LIFT
    rows = (
        observed.filter(previous_best.is_finite(), previous_best > 0)
        .select(*keys, "Date", "attempt_num", "made", "prev_made", "weight_kg", "last_best_kg")
        .with_columns(
            (pl.col("weight_kg") / previous_best)
            .cut(LOAD_RATIO_BREAKS)
            .cast(pl.String)
            .alias("_relative_load"),
            pl.col("prev_made").fill_null(-1).alias("_previous_outcome"),
            pl.min_horizontal(pl.col("Date"), pl.lit(training_end + timedelta(days=1))).alias(
                "_fit_before"
            ),
        )
        .sort("_fit_before")
    )
    groups = [*_DIFFICULTY_GROUP, "_relative_load"]
    rows = _attach_past_counts(rows, groups, "load", training_end)
    rows = _attach_past_counts(rows, _DIFFICULTY_GROUP, "slot", training_end)
    slot_rate = pl.col("_makes_slot") / pl.col("_attempts_slot")
    expected = (pl.col("_makes_load").fill_null(0) + DIFFICULTY_PSEUDO_ATTEMPTS * slot_rate) / (
        pl.col("_attempts_load").fill_null(0) + DIFFICULTY_PSEUDO_ATTEMPTS
    )
    return rows.select(
        *keys, "Date", "attempt_num", "made", expected.alias("expected_make")
    ).filter(pl.col("expected_make").is_not_null())


def _recency_weight(column: str) -> pl.Expr:
    return 2.0 ** (pl.col(column).dt.epoch("d") / HISTORY_HALF_LIFE_DAYS)


def attach_reliability(attempts: pl.LazyFrame, scored_history: pl.LazyFrame) -> pl.LazyFrame:
    """Attach a shrunk average of earlier same-lift make residuals."""
    weight = _recency_weight("Date")
    weighted_error = weight * (pl.col("made") - pl.col("expected_make"))
    totals = [
        weighted_error.sum().alias("_residual_0"),
        weight.sum().alias("_weight_0"),
    ]
    for slot in range(1, 4):
        in_slot = pl.col("attempt_num") == slot
        totals.extend(
            [
                weighted_error.filter(in_slot).sum().alias(f"_residual_{slot}"),
                weight.filter(in_slot).sum().alias(f"_weight_{slot}"),
            ]
        )
    history = (
        scored_history.group_by(*LIFTER_LIFT, "Date")
        .agg(*totals)
        .sort("Date")
        .with_columns(pl.exclude(*LIFTER_LIFT, "Date").cum_sum().over(LIFTER_LIFT))
        .rename({"Date": "_reliability_date"})
    )
    # Express shrinkage in effective attempts at the prediction date.
    prior_weight = RELIABILITY_PSEUDO_ATTEMPTS * _recency_weight("Date")
    return (
        attempts.sort("Date", maintain_order=True)
        .join_asof(
            history,
            left_on="Date",
            right_on="_reliability_date",
            by=LIFTER_LIFT,
            allow_exact_matches=False,
            check_sortedness=False,
        )
        .with_columns(
            (pl.col(f"_residual_{slot}") / (pl.col(f"_weight_{slot}") + prior_weight))
            .fill_null(0)
            .alias(feature)
            for slot, feature in enumerate(RELIABILITY_FEATURES)
        )
        .drop(
            "_reliability_date",
            *(f"_residual_{s}" for s in range(4)),
            *(f"_weight_{s}" for s in range(4)),
        )
    )

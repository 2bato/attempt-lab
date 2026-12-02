"""Derive explicitly retrospective age estimates for historical analyses."""

import polars as pl


def _completed_years(at: pl.Expr, birth: pl.Expr) -> pl.Expr:
    at_month_day = at.dt.month().cast(pl.Int32) * 100 + at.dt.day()
    birth_month_day = birth.dt.month().cast(pl.Int32) * 100 + birth.dt.day()
    return at.dt.year() - birth.dt.year() - (at_month_day < birth_month_day).cast(pl.Int32)


def add_retrospective_ages(meets: pl.DataFrame) -> pl.DataFrame:
    """Estimate missing ages from the next consistent recorded age of the same lifter."""
    source_date = "retrospective_age_source_date"
    later_reports = (
        meets.group_by("Name", "Date")
        .agg(
            pl.col("age_at_meet").drop_nulls().n_unique().alias("_distinct_ages"),
            pl.col("age_at_meet").max().alias("_later_age"),
            pl.col("_age_conflict").any(),
        )
        .filter(pl.col("_distinct_ages") == 1, ~pl.col("_age_conflict"))
        .select("Name", pl.col("Date").alias(source_date), "_later_age")
        .sort(source_date)
    )
    missing = (
        meets.filter(pl.col("age_at_meet").is_null(), ~pl.col("_age_conflict"))
        .select("meet_entry_id", "Name", "Date")
        .sort("Date")
        .join_asof(
            later_reports,
            left_on="Date",
            right_on=source_date,
            by="Name",
            strategy="forward",
            allow_exact_matches=False,
            check_sortedness=False,  # Both date keys have been sorted.
        )
    )
    later = pl.col(source_date)
    later_age = pl.col("_later_age")
    # An integer records completed years. A half-year can represent either adjacent
    # integer, so expand the possible birthday range before projecting it back.
    latest_birth = later.dt.offset_by(pl.format("-{}y", later_age.floor().cast(pl.Int32)))
    earliest_birth = later.dt.offset_by(
        pl.format("-{}y", later_age.ceil().cast(pl.Int32) + 1)
    ) + pl.duration(days=1)
    youngest = _completed_years(pl.col("Date"), latest_birth)
    oldest = _completed_years(pl.col("Date"), earliest_birth)
    midpoint = (youngest + oldest) / 2
    estimates = (
        missing.with_columns(midpoint.alias("_inferred_age"))
        .filter((youngest >= 0) & (pl.col("_inferred_age") > 0))
        .select("meet_entry_id", "_inferred_age", source_date)
    )
    return (
        meets.join(estimates, on="meet_entry_id", how="left", validate="1:1", maintain_order="left")
        .with_columns(
            pl.coalesce("age_at_meet", "_inferred_age").alias("retrospective_age_at_meet")
        )
        .drop("_age_conflict", "_inferred_age")
    )

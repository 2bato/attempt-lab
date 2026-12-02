"""Predict a lift's next competition best using strictly earlier results."""

from datetime import date, timedelta

import polars as pl

from attempt_lab.config import LIFT_COLUMN_PREFIX, TRAIN_END_DATE

MEET_COLUMNS = ["meet_entry_id", "Name", "Date", "split", "Sex", "BodyweightKg"]
LIFTER_LIFT = ["Name", "lift"]
MIN_OBSERVATIONS = 30
MIN_SD_KG = 2.5
DAYS_PER_YEAR = 365.25
BODYWEIGHT_RATIO_RANGE = (0.8, 1.25)
# A broad starting distribution for the earliest dates with no usable population sample.
INITIAL_MEAN_KG = 100.0
INITIAL_SD_KG = 75.0


def lift_outcomes(meets: pl.LazyFrame) -> pl.LazyFrame:
    """Describe the first three attempts on each lift, including missing bests."""
    # Older meet tables have no age reconciled across divisions.
    age = (
        pl.col("age_at_meet")
        if "age_at_meet" in meets.collect_schema()
        else pl.lit(None, pl.Float64)
    )
    lifts = []
    for lift, prefix in LIFT_COLUMN_PREFIX.items():
        attempts = [pl.col(f"{prefix}{number}Kg") for number in (1, 2, 3)]
        valid = [attempt.is_finite() & (attempt != 0) for attempt in attempts]
        lifts.append(
            meets.select(
                *MEET_COLUMNS,
                age.alias("age_at_meet"),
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
    """Attach the best result and its weigh-in from the latest earlier success date."""
    # Same-date performances become one history observation for later meets.
    successful_dates = (
        outcomes.filter(pl.col("best_kg").is_not_null())
        .group_by(*LIFTER_LIFT, "Date")
        .agg(
            pl.col("best_kg").max().alias("last_best_kg"),
            pl.col("BodyweightKg")
            .sort_by("best_kg", "meet_entry_id", descending=[True, False])
            .first()
            .alias("last_best_bodyweight_kg"),
        )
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


def _attach_training_totals(
    rows: pl.DataFrame,
    groups: list[str],
    totals: list[pl.Expr],
) -> pl.DataFrame:
    """Join expanding sufficient statistics, frozen at the end of training."""
    training_end = date.fromisoformat(TRAIN_END_DATE)
    stats_date = "_stats_date"
    pooled = (
        rows.filter(pl.col("Date") <= training_end)
        .group_by(*groups, pl.col("Date").alias(stats_date))
        .agg(*totals)
        .sort(stats_date)
        .with_columns(pl.exclude(*groups, stats_date).cum_sum().over(groups))
    )
    # _fit_before is nondecreasing in Date because it is clamped to the cutoff.
    return rows.join_asof(
        pooled,
        left_on="_fit_before",
        right_on=stats_date,
        by=groups,
        allow_exact_matches=False,
        check_sortedness=False,
    ).drop(stats_date)


def _population_parameters(suffix: str) -> tuple[pl.Expr, pl.Expr]:
    count = pl.col(f"_population_count_{suffix}")
    mean = pl.col(f"_population_sum_{suffix}") / count
    variance = (pl.col(f"_population_sq_sum_{suffix}") / count - mean**2).clip(
        lower_bound=MIN_SD_KG**2
    )
    return pl.when(count >= MIN_OBSERVATIONS).then(mean), pl.when(count >= MIN_OBSERVATIONS).then(
        variance
    )


def _population_totals(suffix: str) -> list[pl.Expr]:
    best = pl.col("best_kg").filter(pl.col("last_best_kg").is_null())
    return [
        best.count().cast(pl.Int64).alias(f"_population_count_{suffix}"),
        best.sum().alias(f"_population_sum_{suffix}"),
        (best**2).sum().alias(f"_population_sq_sum_{suffix}"),
    ]


def bodyweight_directions() -> dict[str, pl.Expr]:
    """Identify recorded changes inside the fitted range."""
    ratio = pl.col("bodyweight_ratio")
    usable = ratio.is_between(*BODYWEIGHT_RATIO_RANGE)
    return {"lighter": usable & (ratio < 1), "heavier": usable & (ratio > 1)}


def _bodyweight_totals(suffix: str, cohort: pl.Expr) -> list[pl.Expr]:
    ratio = pl.col("bodyweight_ratio")
    lift_change = (pl.col("best_kg") / pl.col("last_best_kg")).log()
    paired = cohort & lift_change.is_finite()
    mass_change = ratio.filter(paired).log()
    return [
        mass_change.count().cast(pl.Int64).alias(f"_mass_count_{suffix}"),
        mass_change.sum().alias(f"_mass_sum_{suffix}"),
        (mass_change**2).sum().alias(f"_mass_sq_sum_{suffix}"),
        lift_change.filter(paired).sum().alias(f"_lift_change_sum_{suffix}"),
        (ratio.log() * lift_change).filter(paired).sum().alias(f"_mass_lift_change_sum_{suffix}"),
    ]


def _bodyweight_exponent(suffix: str) -> pl.Expr:
    count = pl.col(f"_mass_count_{suffix}")
    mean_mass = pl.col(f"_mass_sum_{suffix}") / count
    mean_lift = pl.col(f"_lift_change_sum_{suffix}") / count
    variance = pl.col(f"_mass_sq_sum_{suffix}") / count - mean_mass**2
    covariance = pl.col(f"_mass_lift_change_sum_{suffix}") / count - mean_mass * mean_lift
    return pl.when((count >= MIN_OBSERVATIONS) & (variance > 1e-12)).then(covariance / variance)


def add_strength_priors(history: pl.DataFrame) -> pl.DataFrame:
    """Estimate strength with fixed or gap-dependent spread and optional weigh-in context."""
    cutoff = date.fromisoformat(TRAIN_END_DATE) + timedelta(days=1)
    weigh_in = pl.col("BodyweightKg")
    previous_weigh_in = pl.col("last_best_bodyweight_kg")
    weigh_in_ratio = weigh_in / previous_weigh_in
    rows = history.with_columns(
        pl.min_horizontal(pl.col("Date"), pl.lit(cutoff)).alias("_fit_before"),
        (pl.col("gap_days") / DAYS_PER_YEAR).alias("_gap_years"),
        ((pl.col("best_kg") - pl.col("last_best_kg")) ** 2).alias("_sq_error"),
        pl.when(
            (weigh_in > 0)
            & (previous_weigh_in > 0)
            & weigh_in_ratio.is_finite()
            & (weigh_in_ratio > 0)
        )
        .then(weigh_in_ratio)
        .alias("bodyweight_ratio"),
    ).sort("_fit_before")
    ratio = pl.col("bodyweight_ratio")
    usable = ratio.is_between(*BODYWEIGHT_RATIO_RANGE)
    directions = bodyweight_directions()
    eligible_gaps = pl.col("_gap_years").filter(pl.col("_sq_error").is_not_null())
    pooled = _attach_training_totals(
        rows,
        ["lift"],
        [
            *_population_totals("lift"),
            pl.col("_sq_error").count().cast(pl.Int64).alias("_warm_count"),
            pl.col("_sq_error").sum().alias("_warm_sq_error_sum"),
            eligible_gaps.sum().alias("_gap_sum"),
            (eligible_gaps**2).sum().alias("_gap_sq_sum"),
            (pl.col("_gap_years") * pl.col("_sq_error")).sum().alias("_gap_times_error_sum"),
            *_bodyweight_totals("shared", usable),
            *_bodyweight_totals("lighter", directions["lighter"]),
            *_bodyweight_totals("heavier", directions["heavier"]),
        ],
    )
    pooled = _attach_training_totals(pooled, ["lift", "Sex"], _population_totals("sex"))
    sex_mean, sex_variance = _population_parameters("sex")
    lift_mean, lift_variance = _population_parameters("lift")
    population_mean = pl.coalesce(sex_mean, lift_mean, INITIAL_MEAN_KG)
    population_variance = pl.coalesce(sex_variance, lift_variance, INITIAL_SD_KG**2)

    count = pl.col("_warm_count")
    mse = pl.col("_warm_sq_error_sum") / count
    mean_gap = pl.col("_gap_sum") / count
    gap_variance = pl.col("_gap_sq_sum") / count - mean_gap**2
    gap_error_covariance = pl.col("_gap_times_error_sum") / count - mean_gap * mse
    growth = (
        pl.when(gap_variance > 1e-12)
        .then((gap_error_covariance / gap_variance).clip(lower_bound=0))
        .otherwise(0)
    )
    initial_variance = (mse - growth * mean_gap).clip(lower_bound=MIN_SD_KG**2)
    warm = pl.col("last_best_kg").is_not_null()
    fit_available = warm & (count >= MIN_OBSERVATIONS)
    priors = pooled.with_columns(
        pl.coalesce(pl.col("last_best_kg"), population_mean).alias("prior_mean_kg"),
        pl.when(fit_available)
        .then(mse.clip(lower_bound=MIN_SD_KG**2))
        .otherwise(population_variance)
        .sqrt()
        .alias("fixed_sd_kg"),
        pl.when(fit_available)
        .then(initial_variance + growth * pl.col("_gap_years"))
        .otherwise(population_variance)
        .sqrt()
        .alias("gap_sd_kg"),
        _bodyweight_exponent("shared").alias("bodyweight_exponent"),
        _bodyweight_exponent("lighter").alias("lighter_bodyweight_exponent"),
        _bodyweight_exponent("heavier").alias("heavier_bodyweight_exponent"),
    )
    mean = pl.col("prior_mean_kg")
    shared_exponent = pl.when(usable).then(pl.col("bodyweight_exponent"))
    directional_exponent = (
        pl.when(directions["lighter"])
        .then(pl.col("lighter_bodyweight_exponent"))
        .when(directions["heavier"])
        .then(pl.col("heavier_bodyweight_exponent"))
    )
    return priors.select(
        *history.columns,
        "prior_mean_kg",
        "fixed_sd_kg",
        "gap_sd_kg",
        "bodyweight_ratio",
        "bodyweight_exponent",
        "lighter_bodyweight_exponent",
        "heavier_bodyweight_exponent",
        (mean * ratio.pow(shared_exponent)).fill_null(mean).alias("bodyweight_mean_kg"),
        (mean * ratio.pow(directional_exponent)).fill_null(mean).alias("directional_mean_kg"),
    )

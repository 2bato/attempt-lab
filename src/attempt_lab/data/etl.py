"""Canonical Polars ETL transforming OpenPowerlifting CSV into Parquet datasets."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import polars as pl

from attempt_lab.config import (
    ATTEMPTS_PARQUET,
    ETL_SUMMARY_PATH,
    EXCLUDED_PLACES,
    LIFT_COLUMN_PREFIX,
    LIFTS,
    MANIFEST_PATH,
    MEETS_PARQUET,
    PROCESSED_DIR,
    RAW_DIR,
    TRAIN_END_DATE,
    VAL_END_DATE,
)
from attempt_lab.data.age import add_retrospective_ages

ATTEMPT_COLS = [
    f"{prefix}{num}Kg"
    for prefix in LIFT_COLUMN_PREFIX.values()
    for num in (1, 2, 3)
]

FLOAT_COLS = (
    "Age",
    "BodyweightKg",
    "Squat1Kg",
    "Squat2Kg",
    "Squat3Kg",
    "Squat4Kg",
    "Best3SquatKg",
    "Bench1Kg",
    "Bench2Kg",
    "Bench3Kg",
    "Bench4Kg",
    "Best3BenchKg",
    "Deadlift1Kg",
    "Deadlift2Kg",
    "Deadlift3Kg",
    "Deadlift4Kg",
    "Best3DeadliftKg",
    "TotalKg",
    "Dots",
    "Wilks",
    "Glossbrenner",
    "Goodlift",
)

STRING_COLS = (
    "Name",
    "Sex",
    "Event",
    "Equipment",
    "AgeClass",
    "BirthYearClass",
    "Division",
    "WeightClassKg",
    "Place",
    "Tested",
    "Country",
    "State",
    "Federation",
    "ParentFederation",
    "Date",
    "MeetCountry",
    "MeetState",
    "MeetTown",
    "MeetName",
    "Sanctioned",
)

CSV_SCHEMA_OVERRIDES: dict[str, pl.DataType] = {
    **{c: pl.Float64 for c in FLOAT_COLS},
    **{c: pl.String for c in STRING_COLS},
}

DEDUPE_KEY = ["Name", "Date", "MeetName", "Federation", "Equipment", "Event"]


def resolve_raw_csv(raw_dir: Path = RAW_DIR) -> Path:
    """Locate the extracted OpenPowerlifting CSV via manifest.json or glob fallback."""
    manifest_path = raw_dir / MANIFEST_PATH.name
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        csv_path = raw_dir / manifest["csv_filename"]
        if csv_path.exists():
            return csv_path
    candidates = sorted(raw_dir.glob("openpowerlifting-*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No OpenPowerlifting CSV found in {raw_dir}. "
            "Run `python -m attempt_lab.data.download`."
        )
    return candidates[-1]


def transform_raw_frame(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Clean, deduplicate, and reshape an OpenPowerlifting DataFrame into meets + attempts."""
    raw_rows = df.height

    # Normalize empty strings in key string columns if constructed outside CSV reader.
    raw_sbd = df.filter((pl.col("Event") == "SBD") & (pl.col("Equipment") == "Raw"))
    raw_sbd_rows = raw_sbd.height

    raw_sbd_tested = raw_sbd.filter((pl.col("Tested") == "Yes").fill_null(False))
    raw_sbd_tested_rows = raw_sbd_tested.height
    dropped_untested_rows = raw_sbd_rows - raw_sbd_tested_rows

    excluded_place_counts: dict[str, int] = {}
    for code in EXCLUDED_PLACES:
        excluded_place_counts[code] = raw_sbd_tested.filter(pl.col("Place") == code).height

    after_place = raw_sbd_tested.filter(
        ~pl.col("Place").is_in(list(EXCLUDED_PLACES)).fill_null(False)
    )
    after_place_rows = after_place.height

    has_attempt_detail = after_place.filter(
        pl.any_horizontal(
            pl.col("Squat1Kg").is_not_null(),
            pl.col("Bench1Kg").is_not_null(),
            pl.col("Deadlift1Kg").is_not_null(),
        )
    )
    dropped_missing_attempts = after_place_rows - has_attempt_detail.height
    with_attempts_rows = has_attempt_detail.height

    # Deduplicate multi-division entries per physical meet performance.
    non_null_attempt_count = pl.sum_horizontal(
        [pl.col(c).is_not_null().cast(pl.Int8) for c in ATTEMPT_COLS]
    )
    numeric_place = pl.col("Place").cast(pl.Int64, strict=False)
    age = pl.col("Age")
    reported_age = pl.when(age.is_finite() & (age > 0)).then(age)
    distinct_ages = reported_age.drop_nulls().n_unique().over(DEDUPE_KEY)

    ranked = (
        has_attempt_detail.with_columns(
            [
                non_null_attempt_count.alias("_attempt_non_nulls"),
                pl.col("TotalKg").is_not_null().cast(pl.Int8).alias("_has_total"),
                numeric_place.alias("_numeric_place"),
                pl.len().over(DEDUPE_KEY).cast(pl.Int32).alias("divisions_count"),
                pl.when(distinct_ages == 1)
                .then(reported_age.max().over(DEDUPE_KEY))
                .alias("age_at_meet"),
                (distinct_ages > 1).alias("_age_conflict"),
            ]
        )
        .sort(
            by=[
                *DEDUPE_KEY,
                "_attempt_non_nulls",
                "_has_total",
                "_numeric_place",
                "Division",
            ],
            descending=[False, False, False, False, False, False, True, True, False, False],
            nulls_last=True,
        )
        .unique(subset=DEDUPE_KEY, keep="first", maintain_order=True)
        .drop(["_attempt_non_nulls", "_has_total", "_numeric_place"])
    )

    deduped_rows = ranked.height
    multi_division_extra_rows = with_attempts_rows - deduped_rows

    train_end = date.fromisoformat(TRAIN_END_DATE)
    val_end = date.fromisoformat(VAL_END_DATE)

    meets_base = (
        ranked.with_columns(pl.col("Date").str.to_date("%Y-%m-%d").alias("Date"))
        .with_columns(
            [
                pl.col("Date").dt.year().cast(pl.Int16).alias("year"),
                pl.when(pl.col("Date") <= train_end)
                .then(pl.lit("train"))
                .when(pl.col("Date") <= val_end)
                .then(pl.lit("val"))
                .otherwise(pl.lit("test"))
                .alias("split"),
                (
                    (pl.col("Place") == "DQ").fill_null(False)
                    | (pl.col("TotalKg").is_null() & ~(pl.col("Place") == "G").fill_null(False))
                ).alias("is_bombout"),
            ]
        )
        .sort(["Date", "MeetName", "Federation", "Name"])
        .with_row_index("meet_entry_id", offset=0)
        .with_columns(pl.col("meet_entry_id").cast(pl.Int64))
    )

    # Strictly causal longitudinal history per lifter using strictly earlier competition dates.
    lifter_dates = (
        meets_base.group_by(["Name", "Date"])
        .agg(pl.len().cast(pl.Int32).alias("_n_on_date"))
        .sort(["Name", "Date"])
        .with_columns(
            [
                (
                    pl.col("_n_on_date").cum_sum().over("Name") - pl.col("_n_on_date")
                )
                .cast(pl.Int32)
                .alias("prior_meet_count"),
                (pl.col("Date") - pl.col("Date").shift(1).over("Name"))
                .dt.total_days()
                .cast(pl.Int32)
                .alias("days_since_prev_meet"),
            ]
        )
        .drop("_n_on_date")
    )

    meets = add_retrospective_ages(meets_base.join(lifter_dates, on=["Name", "Date"], how="left"))

    # Build long-format attempts table (9 slots per meet_entry_id).
    shared_cols = [
        "meet_entry_id",
        "Name",
        "Date",
        "split",
        "Sex",
        "Tested",
        "Federation",
        "BodyweightKg",
    ]
    attempt_frames: list[pl.DataFrame] = []
    for lift in LIFTS:
        prefix = LIFT_COLUMN_PREFIX[lift]
        for attempt_num in (1, 2, 3):
            col_name = f"{prefix}{attempt_num}Kg"
            part = meets.select(
                [
                    *shared_cols,
                    pl.lit(lift).alias("lift"),
                    pl.lit(attempt_num, dtype=pl.Int8).alias("attempt_num"),
                    pl.col(col_name).alias("raw_kg"),
                ]
            )
            attempt_frames.append(part)

    attempts = (
        pl.concat(attempt_frames, how="vertical")
        .with_columns(
            (pl.col("raw_kg").is_not_null() & (pl.col("raw_kg") != 0.0)).alias("is_taken")
        )
        .with_columns(
            [
                pl.when(pl.col("is_taken"))
                .then(pl.col("raw_kg").abs())
                .otherwise(None)
                .cast(pl.Float64)
                .alias("weight_kg"),
                pl.when(pl.col("is_taken") & (pl.col("raw_kg") > 0))
                .then(1)
                .when(pl.col("is_taken") & (pl.col("raw_kg") < 0))
                .then(0)
                .otherwise(None)
                .cast(pl.Int8)
                .alias("made"),
            ]
        )
        .sort(["meet_entry_id", "lift", "attempt_num"])
        .with_columns(
            [
                pl.col("weight_kg")
                .shift(1)
                .over(["meet_entry_id", "lift"])
                .alias("prev_weight_kg"),
                pl.col("made").shift(1).over(["meet_entry_id", "lift"]).alias("prev_made"),
            ]
        )
        .with_columns((pl.col("weight_kg") - pl.col("prev_weight_kg")).alias("jump_kg"))
        .with_columns(
            pl.when(pl.col("prev_weight_kg") > 0)
            .then(pl.col("jump_kg") / pl.col("prev_weight_kg"))
            .otherwise(None)
            .cast(pl.Float64)
            .alias("jump_pct")
        )
        .with_columns(
            [
                (
                    pl.col("is_taken")
                    & pl.col("prev_weight_kg").is_not_null()
                    & (pl.col("weight_kg") < pl.col("prev_weight_kg"))
                )
                .fill_null(False)
                .alias("is_weight_decrease"),
                (
                    pl.col("is_taken")
                    & (pl.col("prev_made") == 1)
                    & pl.col("prev_weight_kg").is_not_null()
                    & (pl.col("weight_kg") <= pl.col("prev_weight_kg"))
                )
                .fill_null(False)
                .alias("is_illegal_repeat_after_make"),
            ]
        )
    )

    summary = {
        "raw_rows": raw_rows,
        "raw_sbd_rows": raw_sbd_rows,
        "dropped_untested_rows": dropped_untested_rows,
        "raw_sbd_tested_rows": raw_sbd_tested_rows,
        "excluded_place_counts": excluded_place_counts,
        "after_place_rows": after_place_rows,
        "dropped_missing_attempts": dropped_missing_attempts,
        "with_attempts_rows": with_attempts_rows,
        "deduped_meet_entries": deduped_rows,
        "multi_division_extra_rows": multi_division_extra_rows,
        "dq_retained_rows": meets.filter(pl.col("Place") == "DQ").height,
        "guest_retained_rows": meets.filter(pl.col("Place") == "G").height,
        "age_at_meet_rows": meets["age_at_meet"].count(),
        "retrospective_age_rows": meets["retrospective_age_source_date"].count(),
        "bombout_rows": meets.filter(pl.col("is_bombout")).height,
        "unique_lifters": meets.select(pl.col("Name").n_unique()).item(),
        "total_attempt_slots": attempts.height,
        "taken_attempts": attempts.filter(pl.col("is_taken")).height,
    }
    return meets, attempts, summary


def run_etl(
    csv_path: Path | None = None,
    processed_dir: Path = PROCESSED_DIR,
) -> dict:
    """Read raw OpenPowerlifting CSV, transform, and write Parquet + summary JSON."""
    resolved_csv = csv_path or resolve_raw_csv()
    processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading {resolved_csv} ...")
    df = pl.read_csv(
        resolved_csv,
        schema_overrides=CSV_SCHEMA_OVERRIDES,
        null_values=[""],
        ignore_errors=False,
    )
    meets, attempts, summary = transform_raw_frame(df)
    summary["source_csv"] = resolved_csv.name

    meets_out = processed_dir / MEETS_PARQUET.name
    attempts_out = processed_dir / ATTEMPTS_PARQUET.name
    summary_out = processed_dir / ETL_SUMMARY_PATH.name

    meets.write_parquet(meets_out, compression="zstd")
    attempts.write_parquet(attempts_out, compression="zstd")
    summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"Wrote {meets.height:,} meets -> {meets_out} and "
        f"{attempts.height:,} attempt slots -> {attempts_out}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=None, help="Optional path to raw CSV")
    args = parser.parse_args()
    run_etl(csv_path=args.csv)


if __name__ == "__main__":
    main()

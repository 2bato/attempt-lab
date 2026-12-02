"""Data-invariant and unit tests for the OpenPowerlifting ETL pipeline."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from attempt_lab.config import ATTEMPTS_PARQUET, MEETS_PARQUET
from attempt_lab.data.etl import CSV_SCHEMA_OVERRIDES, DEDUPE_KEY, transform_raw_frame


def _synthetic_raw_df(rows: list[dict]) -> pl.DataFrame:
    """Build a minimal raw OpenPowerlifting-shaped DataFrame for unit tests."""
    all_cols = list(CSV_SCHEMA_OVERRIDES.keys())
    normalized: list[dict] = []
    for row in rows:
        base = {col: None for col in all_cols}
        base.update(row)
        normalized.append(base)
    return pl.DataFrame(normalized, schema=CSV_SCHEMA_OVERRIDES)


def test_deduplication_and_longitudinal_causality() -> None:
    """Multi-division entries collapse to one row; same-day meets do not leak."""
    raw = _synthetic_raw_df(
        [
            # Lifter A competes in both Junior and Open at Meet 1 (same physical performance)
            {
                "Name": "Lifter A",
                "Sex": "M",
                "Event": "SBD",
                "Equipment": "Raw",
                "Tested": "Yes",
                "Division": "Open",
                "BodyweightKg": 82.5,
                "Squat1Kg": 200.0,
                "Squat2Kg": 210.0,
                "Squat3Kg": -220.0,
                "Bench1Kg": 130.0,
                "Deadlift1Kg": 240.0,
                "TotalKg": 580.0,
                "Place": "2",
                "Federation": "CPU",
                "Date": "2023-05-01",
                "MeetName": "Spring Classic",
            },
            {
                "Name": "Lifter A",
                "Sex": "M",
                "Event": "SBD",
                "Equipment": "Raw",
                "Tested": "Yes",
                "Division": "Junior",
                "BodyweightKg": 82.5,
                "Squat1Kg": 200.0,
                "Squat2Kg": 210.0,
                "Squat3Kg": -220.0,
                "Bench1Kg": 130.0,
                "Deadlift1Kg": 240.0,
                "TotalKg": 580.0,
                "Place": "1",
                "Federation": "CPU",
                "Date": "2023-05-01",
                "MeetName": "Spring Classic",
            },
            # Lifter A later bombs out at a 2024 meet (must be retained!)
            {
                "Name": "Lifter A",
                "Sex": "M",
                "Event": "SBD",
                "Equipment": "Raw",
                "Tested": "Yes",
                "Division": "Junior",
                "BodyweightKg": 82.8,
                "Squat1Kg": -215.0,
                "Squat2Kg": -215.0,
                "Squat3Kg": -215.0,
                "TotalKg": None,
                "Place": "DQ",
                "Federation": "CPU",
                "Date": "2024-06-01",
                "MeetName": "Nationals",
            },
            # Excluded place codes, untested rows, and non-Raw / non-SBD rows
            {
                "Name": "Lifter B",
                "Sex": "F",
                "Event": "SBD",
                "Equipment": "Raw",
                "Tested": "Yes",
                "Division": "Open",
                "Squat1Kg": 100.0,
                "Place": "NS",
                "Federation": "USAPL",
                "Date": "2024-06-01",
                "MeetName": "Nationals",
            },
            {
                "Name": "Lifter Untested",
                "Sex": "M",
                "Event": "SBD",
                "Equipment": "Raw",
                "Tested": None,
                "Division": "Open",
                "Squat1Kg": 250.0,
                "Place": "1",
                "Federation": "WRPF",
                "Date": "2024-06-01",
                "MeetName": "Untested Pro",
            },
            {
                "Name": "Lifter C",
                "Sex": "M",
                "Event": "B",
                "Equipment": "Raw",
                "Tested": "Yes",
                "Bench1Kg": 150.0,
                "Place": "1",
                "Federation": "USAPL",
                "Date": "2024-06-01",
                "MeetName": "Bench Only",
            },
        ]
    )

    meets, attempts, summary = transform_raw_frame(raw)

    assert summary["deduped_meet_entries"] == 2
    assert summary["multi_division_extra_rows"] == 1
    assert summary["dq_retained_rows"] == 1
    assert summary["dropped_untested_rows"] == 1
    assert summary["excluded_place_counts"]["NS"] == 1

    meets_sorted = meets.sort("Date")
    assert meets_sorted["divisions_count"].to_list() == [2, 1]
    assert meets_sorted["prior_meet_count"].to_list() == [0, 1]
    assert meets_sorted["days_since_prev_meet"].to_list() == [None, 397]
    assert meets_sorted["split"].to_list() == ["train", "val"]
    assert meets_sorted["is_bombout"].to_list() == [False, True]

    # 2 meets * 9 slots = 18 attempt slots
    assert attempts.height == 18

    sq_first_meet = attempts.filter(
        (pl.col("meet_entry_id") == meets_sorted["meet_entry_id"][0]) & (pl.col("lift") == "squat")
    ).sort("attempt_num")
    assert sq_first_meet["made"].to_list() == [1, 1, 0]
    assert sq_first_meet["weight_kg"].to_list() == [200.0, 210.0, 220.0]
    assert sq_first_meet["jump_kg"].to_list() == [None, 10.0, 10.0]


def test_guest_performances_are_retained_and_deduplicated() -> None:
    guest = {
        "Name": "Guest Lifter",
        "Event": "SBD",
        "Equipment": "Raw",
        "Tested": "Yes",
        "Squat1Kg": 150.0,
        "Bench1Kg": 90.0,
        "Deadlift1Kg": 180.0,
        "Place": "G",
        "Date": "2024-06-01",
        "MeetName": "Open",
        "Federation": "CPU",
    }
    raw = _synthetic_raw_df(
        [
            guest,
            {**guest, "Name": "Two Divisions", "Division": "Guest", "TotalKg": 420.0},
            {**guest, "Name": "Two Divisions", "Division": "Open", "Place": "1", "TotalKg": 420.0},
        ]
    )
    meets, attempts, summary = transform_raw_frame(raw)
    assert meets.sort("Name").select("Place", "is_bombout").rows() == [("G", False), ("1", False)]
    assert summary["guest_retained_rows"] == 1
    assert summary["multi_division_extra_rows"] == 1
    assert attempts.filter(pl.col("Name") == "Guest Lifter")["made"].sum() == 3


def test_age_is_reconciled_independently_of_the_chosen_performance() -> None:
    meet = {
        "Event": "SBD",
        "Equipment": "Raw",
        "Tested": "Yes",
        "Federation": "CPU",
        "Date": "2024-06-01",
        "MeetName": "Open",
        "Squat1Kg": 150.0,
    }
    raw = _synthetic_raw_df(
        [
            {**meet, "Name": "Conflict", "Division": "Junior", "Age": 19.0},
            {**meet, "Name": "Conflict", "Division": "Open", "Age": 20.5, "Squat2Kg": 155.0},
            {**meet, "Name": "One Age", "Division": "Junior", "Age": 19.5},
            {**meet, "Name": "One Age", "Division": "Open", "Squat2Kg": 155.0},
            {**meet, "Name": "Unknown", "Division": "Open", "Age": float("inf")},
        ]
    )
    meets, _, summary = transform_raw_frame(raw)
    rows = meets.sort("Name").select("Name", "Division", "age_at_meet").rows()
    assert rows == [
        ("Conflict", "Open", None),
        ("One Age", "Open", 19.5),
        ("Unknown", "Open", None),
    ]
    assert summary["age_at_meet_rows"] == 1


def test_retrospective_age_uses_the_next_known_date_and_preserves_observed_age() -> None:
    base = {
        "Name": "Age History",
        "Event": "SBD",
        "Equipment": "Raw",
        "Tested": "Yes",
        "Squat1Kg": 150.0,
        "MeetName": "Open",
        "Federation": "CPU",
    }
    raw = _synthetic_raw_df(
        [
            {**base, "Date": "2021-01-01"},
            {**base, "Date": "2022-01-01", "Division": "Junior", "Age": 18.0},
            {**base, "Date": "2022-01-01", "Division": "Open", "Age": 22.0},
            {**base, "Date": "2023-07-01"},
            {**base, "Date": "2024-01-01", "Age": 21.5},
            {**base, "Date": "2025-01-01"},
        ]
    )
    meets, _, summary = transform_raw_frame(raw)
    assert meets.sort("Date").select(
        "age_at_meet", "retrospective_age_at_meet", "retrospective_age_source_date"
    ).rows() == [
        (None, 18.5, date(2024, 1, 1)),
        (None, None, None),
        (None, 21.0, date(2024, 1, 1)),
        (21.5, 21.5, None),
        (None, None, None),
    ]
    assert summary["retrospective_age_rows"] == 2


def test_same_day_meets_do_not_leak_prior_count() -> None:
    """Two distinct meets on the same Date must share the same strictly-earlier prior_meet_count."""
    raw = _synthetic_raw_df(
        [
            {
                "Name": "Double Meet",
                "Sex": "M",
                "Event": "SBD",
                "Equipment": "Raw",
                "Tested": "Yes",
                "Squat1Kg": 180.0,
                "Place": "1",
                "Federation": "Fed1",
                "Date": "2024-03-10",
                "MeetName": "Morning Meet",
            },
            {
                "Name": "Double Meet",
                "Sex": "M",
                "Event": "SBD",
                "Equipment": "Raw",
                "Tested": "Yes",
                "Squat1Kg": 185.0,
                "Place": "1",
                "Federation": "Fed2",
                "Date": "2024-03-10",
                "MeetName": "Afternoon Meet",
            },
            {
                "Name": "Double Meet",
                "Sex": "M",
                "Event": "SBD",
                "Equipment": "Raw",
                "Tested": "Yes",
                "Squat1Kg": 190.0,
                "Place": "1",
                "Federation": "Fed1",
                "Date": "2025-01-15",
                "MeetName": "Next Year Meet",
            },
        ]
    )
    meets, _, _ = transform_raw_frame(raw)
    meets_sorted = meets.sort("Date", "MeetName")
    assert meets_sorted["prior_meet_count"].to_list() == [0, 0, 2]
    assert meets_sorted["days_since_prev_meet"].to_list() == [None, None, 311]
    assert meets_sorted["split"].to_list() == ["val", "val", "test"]


def test_processed_dataset_invariants() -> None:
    """Verify invariants on the full materialized Parquet artifacts when present."""
    if not MEETS_PARQUET.exists() or not ATTEMPTS_PARQUET.exists():
        pytest.skip("Processed Parquet artifacts not generated yet.")

    meets = pl.read_parquet(MEETS_PARQUET)
    attempts = pl.read_parquet(ATTEMPTS_PARQUET)

    # 1. No multi-division duplicates remain and all entries are drug-tested Raw SBD
    n_unique_keys = meets.select(DEDUPE_KEY).n_unique()
    assert n_unique_keys == meets.height
    assert meets.filter(pl.col("Tested").is_null() | (pl.col("Tested") != "Yes")).height == 0

    # 2. DQ retained, guest status is not a bomb-out, NS/DD absent
    assert meets.filter(pl.col("Place") == "DQ").height > 0
    assert (
        meets.filter(
            pl.col("Place").is_in(["NS", "DD"]) | ((pl.col("Place") == "G") & pl.col("is_bombout"))
        ).height
        == 0
    )

    # 3. Disjoint, chronological splits
    split_bounds = (
        meets.group_by("split")
        .agg(
            pl.col("Date").min().alias("min_date"),
            pl.col("Date").max().alias("max_date"),
        )
        .sort("min_date")
    )
    bounds = {row["split"]: (row["min_date"], row["max_date"]) for row in split_bounds.to_dicts()}
    assert bounds["train"][1] <= date(2023, 12, 31)
    assert bounds["val"][0] >= date(2024, 1, 1)
    assert bounds["val"][1] <= date(2024, 12, 31)
    assert bounds["test"][0] >= date(2025, 1, 1)

    # 4. Longitudinal features are strictly causal
    assert (
        meets.filter(
            pl.col("days_since_prev_meet").is_not_null() & (pl.col("days_since_prev_meet") <= 0)
        ).height
        == 0
    )
    assert (
        meets.filter(
            (pl.col("prior_meet_count") > 0) & pl.col("days_since_prev_meet").is_null()
        ).height
        == 0
    )

    # 5. Attempts table aligns 9-to-1 with meets and sign matches `made`
    assert attempts.height == meets.height * 9
    taken = attempts.filter(pl.col("is_taken"))
    assert taken.filter(~pl.col("made").is_in([0, 1])).height == 0
    assert taken.filter((pl.col("raw_kg") > 0) != (pl.col("made") == 1)).height == 0

    # 6. Sanity check Qiming Fan (Andrew Fan) meets
    qiming = meets.filter(pl.col("Name") == "Qiming Fan")
    assert qiming.height >= 1
    qiming_attempts = attempts.filter(
        pl.col("meet_entry_id").is_in(qiming["meet_entry_id"].implode()) & pl.col("is_taken")
    )
    assert qiming_attempts.height >= 9

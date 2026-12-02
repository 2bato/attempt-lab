"""Shared paths, constants, and temporal split configuration."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DOCS_DIR = ROOT_DIR / "docs"
FIGURES_DIR = DOCS_DIR / "figures"

OPENPOWERLIFTING_URL = (
    "https://openpowerlifting.gitlab.io/opl-csv/files/openpowerlifting-latest.zip"
)
ZIP_FILENAME = "openpowerlifting-latest.zip"
MANIFEST_PATH = RAW_DIR / "manifest.json"

MEETS_PARQUET = PROCESSED_DIR / "meets.parquet"
ATTEMPTS_PARQUET = PROCESSED_DIR / "attempts.parquet"
ETL_SUMMARY_PATH = PROCESSED_DIR / "etl_summary.json"
AUDIT_METRICS_PATH = PROCESSED_DIR / "audit_metrics.json"

# Strict chronological split boundaries (inclusive upper bounds).
TRAIN_END_DATE = "2023-12-31"
VAL_END_DATE = "2024-12-31"

LIFTS = ("squat", "bench", "deadlift")
LIFT_COLUMN_PREFIX = {
    "squat": "Squat",
    "bench": "Bench",
    "deadlift": "Deadlift",
}
EXCLUDED_PLACES = ("NS", "G", "DD")

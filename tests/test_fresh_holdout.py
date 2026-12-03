"""Protect the held-out date boundary against backfills in a later CSV."""

from datetime import date
from pathlib import Path

from attempt_lab.eval.fresh_holdout import _append_raw_rows


def test_append_keeps_only_new_dates_from_updated_export(tmp_path: Path) -> None:
    cutoff = date(2026, 11, 22)
    archived = tmp_path / "archived.csv"
    updated = tmp_path / "updated.csv"
    archived.write_text("Name,Date\nA,2026-11-22\n", encoding="utf-8")
    updated.write_text(
        "Name,Date\nB,2026-11-20\nUpdated A,2026-11-22\nA,2026-11-23\n",
        encoding="utf-8",
    )

    combined = _append_raw_rows(archived, updated, cutoff)
    assert combined is not None
    assert combined.rows() == [("A", "2026-11-22"), ("A", "2026-11-23")]
    assert _append_raw_rows(archived, updated, date(2026, 11, 23)) is None

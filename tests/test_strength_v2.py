"""Tests for Stage 1 v2 causal trajectory features, group folds, and career-PR load ratio."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from attempt_lab.models.monotonic import ALL_MONOTONE_CONSTRAINTS, attempt_features
from attempt_lab.models.strength import DAYS_PER_YEAR
from attempt_lab.models.strength_v2 import (
    build_strength_v2_features,
    lifter_fold,
    lognormal_to_kg_moments,
)


def test_strength_v2_features_are_strictly_causal() -> None:
    """Same-day and future meets never leak into career PR, volatility, or cross-lift priors."""
    meets = pl.DataFrame(
        {
            "meet_entry_id": [1, 2, 3, 4],
            "Name": ["Lifter X"] * 4,
            "Date": [
                date(2022, 1, 1),
                date(2022, 7, 1),
                date(2023, 1, 1),
                date(2023, 1, 1),  # Same-day second meet
            ],
            "split": ["train"] * 4,
            "Sex": ["M"] * 4,
            "BodyweightKg": [82.0, 82.5, 83.0, 83.0],
            "age_at_meet": [21.0, 21.5, 22.0, 22.0],
            "Federation": ["CPU"] * 4,
            "ParentFederation": ["IPF"] * 4,
            "prior_meet_count": [0, 1, 2, 2],
            "days_since_prev_meet": [None, 181, 184, 184],
            "Squat1Kg": [200.0, 210.0, 215.0, 220.0],
            "Squat2Kg": [210.0, 220.0, -225.0, 230.0],
            "Squat3Kg": [-220.0, -230.0, -225.0, -235.0],
            "Bench1Kg": [130.0, -135.0, 140.0, 145.0],
            "Bench2Kg": [135.0, -135.0, None, None],
            "Bench3Kg": [None, -135.0, None, None],
            "Deadlift1Kg": [240.0, 250.0, 260.0, 270.0],
            "Deadlift2Kg": [None, None, None, None],
            "Deadlift3Kg": [None, None, None, None],
        }
    )
    attempts_rows = []
    for row in meets.to_dicts():
        for lift, prefix in (("squat", "Squat"), ("bench", "Bench"), ("deadlift", "Deadlift")):
            for slot in (1, 2, 3):
                raw = row[f"{prefix}{slot}Kg"]
                taken = raw is not None
                attempts_rows.append(
                    {
                        "meet_entry_id": row["meet_entry_id"],
                        "Name": row["Name"],
                        "Date": row["Date"],
                        "split": row["split"],
                        "Sex": row["Sex"],
                        "Federation": row["Federation"],
                        "BodyweightKg": row["BodyweightKg"],
                        "lift": lift,
                        "attempt_num": slot,
                        "is_taken": taken,
                        "weight_kg": abs(raw) if taken else None,
                        "made": (1 if raw > 0 else 0) if taken else None,
                    }
                )
    attempts = pl.DataFrame(attempts_rows)

    v1_priors = pl.DataFrame(
        {
            "meet_entry_id": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
            "lift": ["squat", "bench", "deadlift"] * 4,
            "gap_days": [None, None, None, 181, 181, 181, 184, 184, 184, 184, 184, 184],
            "prior_mean_kg": [
                180.0,
                120.0,
                220.0,
                210.0,
                135.0,
                240.0,
                220.0,
                135.0,
                250.0,
                220.0,
                135.0,
                250.0,
            ],
            "gap_sd_kg": [25.0] * 3 + [15.0] * 9,
            "bodyweight_ratio": [None] * 3 + [82.5 / 82.0] * 3 + [83.0 / 82.5] * 6,
            "bodyweight_mean_kg": [180.0] * 12,
            "directional_mean_kg": [
                180.0,
                120.0,
                220.0,
                210.0,
                135.0,
                240.0,
                220.0,
                135.0,
                250.0,
                220.0,
                135.0,
                250.0,
            ],
            "cold_start_age_mean_kg": [180.0, 120.0, 220.0] * 4,
        }
    )

    feats = build_strength_v2_features(meets.lazy(), attempts.lazy(), v1_priors)

    # Meet 3 and Meet 4 share Date=2023-01-01 -> must see identical strictly prior history!
    m3_sq = feats.filter((pl.col("meet_entry_id") == 3) & (pl.col("lift") == "squat")).to_dicts()[0]
    m4_sq = feats.filter((pl.col("meet_entry_id") == 4) & (pl.col("lift") == "squat")).to_dicts()[0]
    assert m3_sq["career_pr_kg"] == 220.0
    assert m4_sq["career_pr_kg"] == 220.0
    assert m3_sq["meets_last_365d"] == 2  # Meet 1 (365d ago) + Meet 2 (184d ago)
    assert m4_sq["meets_last_365d"] == 2  # Same-day Meet 3 does not leak into Meet 4
    assert m3_sq["prior_squat_best_kg"] == 220.0
    assert m3_sq["prior_bench_best_kg"] == 135.0  # Carried forward from Meet 1 after Meet 2 bomb
    assert m3_sq["prior_deadlift_best_kg"] == 250.0
    assert m3_sq["prior_total_kg"] == 220.0 + 135.0 + 250.0

    # Bench at Meet 3 saw Meet 2 bench bomb (0/3)
    m3_bn = feats.filter((pl.col("meet_entry_id") == 3) & (pl.col("lift") == "bench")).to_dicts()[0]
    assert m3_bn["last_meet_bombed_lift"] == 1
    assert m3_bn["career_pr_kg"] == 135.0

    # Deadlift at Meet 4 has 2 prior meets (240 -> 250 -> 260/270 same day, so only 1 transition)
    m3_dl = feats.filter((pl.col("meet_entry_id") == 3) & (pl.col("lift") == "deadlift"))
    m3_dl = m3_dl.to_dicts()[0]
    assert m3_dl["history_log_volatility"] is None  # Only 1 prior transition (240 -> 250)
    assert DAYS_PER_YEAR == 365.25


def test_lifter_fold_and_lognormal_moments() -> None:
    """Group fold assignment is deterministic by Name and moments remain positive."""
    assert lifter_fold("Qiming Fan") == lifter_fold("Qiming Fan")
    assert 0 <= lifter_fold("Qiming Fan") < 5

    mean_kg, sd_kg = lognormal_to_kg_moments(
        np.array([np.log(250.0), np.log(100.0)]),
        np.array([0.08, 0.001]),
    )
    assert mean_kg[0] > 250.0
    assert sd_kg[0] > 15.0
    assert sd_kg[1] >= 2.5


def test_weight_over_career_pr_is_recomputed_and_monotone() -> None:
    """weight_over_career_pr updates from weight_kg and carries a -1 constraint."""
    frame = pl.DataFrame(
        {
            "weight_kg": [250.0, 255.0, 260.0],
            "strength_mean_kg": [250.0] * 3,
            "strength_sd_kg": [15.0] * 3,
            "career_pr_kg": [265.0] * 3,
        }
    )
    out = attempt_features(frame, ["weight_kg", "weight_over_career_pr"])
    assert out["weight_over_career_pr"].to_list() == pytest.approx(
        [250.0 / 265.0, 255.0 / 265.0, 260.0 / 265.0]
    )
    assert ALL_MONOTONE_CONSTRAINTS["weight_over_career_pr"] == -1
    assert np.all(np.diff(out["weight_over_career_pr"].to_numpy()) > 0)

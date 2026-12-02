"""Tests for Stage 2 v2 dynamic load features, federation encoding, and partitioned models."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from attempt_lab.models.monotonic import (
    ALL_MONOTONE_CONSTRAINTS,
    FEATURE_CONSTRAINTS,
    PartitionedMonotonicModel,
    attempt_features,
    build_federation_vocab,
    fit_partitioned_attempt_model,
    load_monotonic_model,
)


def test_dynamic_load_features_recomputed_and_monotone() -> None:
    """Dynamic jump and ratio features override stale columns and rise strictly with load."""
    frame = pl.DataFrame(
        {
            "weight_kg": [220.0, 222.5, 225.0],
            "strength_mean_kg": [210.0] * 3,
            "strength_sd_kg": [12.0] * 3,
            "prev_weight_kg": [210.0] * 3,
            "prev_made": [1] * 3,
            "opener_weight_kg": [200.0] * 3,
            "opener_made": [1] * 3,
            "history_typical_best_kg": [205.0] * 3,
            "attempt_num": [3] * 3,
            "lift": ["deadlift"] * 3,
            # Stale values that must be ignored when recomputing from weight_kg
            "jump_kg": [0.0, 0.0, 0.0],
            "jump_pct": [0.0, 0.0, 0.0],
        }
    )
    feature_names = [
        *FEATURE_CONSTRAINTS,
        "jump_kg",
        "jump_pct",
        "weight_over_opener",
        "weight_over_typical_best",
    ]
    out = attempt_features(frame, feature_names)
    assert out["jump_kg"].to_list() == pytest.approx([10.0, 12.5, 15.0])
    assert out["jump_pct"].to_list() == pytest.approx([10.0 / 210, 12.5 / 210, 15.0 / 210])
    assert out["weight_over_opener"].to_list() == pytest.approx([1.1, 222.5 / 200, 1.125])
    assert out["weight_over_typical_best"].to_list() == pytest.approx(
        [220.0 / 205, 222.5 / 205, 225.0 / 205]
    )
    for name in feature_names:
        diffs = np.diff(out[name].to_numpy())
        constraint = ALL_MONOTONE_CONSTRAINTS.get(name, 0)
        assert np.all(diffs > 0) if constraint == -1 else np.all(diffs == 0)


def test_federation_vocab_and_sex_encoding() -> None:
    """Train federation vocabulary maps unseen/null federations to 0 and Sex to fixed codes."""
    train = pl.DataFrame(
        {
            "Federation": ["CPU", "CPU", "USAPL", "USAPL", "EPA", None],
        }
    )
    vocab = build_federation_vocab(train, min_attempts=2)
    assert vocab == ("CPU", "USAPL")

    frame = pl.DataFrame(
        {
            "weight_kg": [100.0, 100.0, 100.0, 100.0],
            "strength_mean_kg": [100.0] * 4,
            "strength_sd_kg": [10.0] * 4,
            "Sex": ["F", "M", "Mx", "X"],
            "Federation": ["USAPL", "CPU", "EPA", None],
        }
    )
    out = attempt_features(
        frame,
        ["weight_kg", "sex_code", "federation_code"],
        federation_vocab=vocab,
    )
    assert out["sex_code"].to_list() == [0, 1, 2, None]
    assert out["federation_code"].to_list() == [2, 1, 0, 0]


def test_strength_relative_attempt_features_separate_state_from_candidate_load() -> None:
    frame = pl.DataFrame(
        {
            "weight_kg": [220.0, 225.0, 210.0, 200.0],
            "strength_mean_kg": [210.0] * 4,
            "strength_sd_kg": [10.0] * 4,
            "prev_weight_kg": [215.0, 215.0, None, float("inf")],
            "opener_weight_kg": [195.0, 195.0, None, 0.0],
        }
    )
    features = attempt_features(
        frame,
        [
            "prev_weight_over_prior",
            "prev_load_z",
            "opener_weight_over_prior",
            "opener_load_z",
            "jump_over_prior_sd",
        ],
    )
    assert features["prev_weight_over_prior"].head(2).to_list() == pytest.approx([215 / 210] * 2)
    assert features["opener_weight_over_prior"].head(2).to_list() == pytest.approx([195 / 210] * 2)
    assert features["prev_load_z"].to_list() == [0.5, 0.5, None, None]
    assert features["opener_load_z"].to_list() == [-1.5, -1.5, None, None]
    assert features["jump_over_prior_sd"].to_list() == [0.5, 1.0, None, None]
    assert features.tail(2).null_count().row(0) == (2, 2, 2, 2, 2)
    assert ALL_MONOTONE_CONSTRAINTS["jump_over_prior_sd"] == -1


def test_partitioned_model_round_trip_and_monotonicity() -> None:
    """PartitionedMonotonicModel fits, serializes cleanly, and stays non-increasing in load."""
    rng = np.random.default_rng(7)
    rows = []
    for split, n_meets, base_date in (
        ("train", 160, date(2023, 6, 1)),
        ("val", 80, date(2024, 6, 1)),
    ):
        for i in range(n_meets):
            prior = float(180.0 + (i % 5) * 10.0)
            for lift in ("squat", "bench", "deadlift"):
                for slot in (1, 2, 3):
                    prev_w = prior * (0.88 + 0.04 * (slot - 2)) if slot > 1 else None
                    w = prior * (0.88 + 0.04 * (slot - 1)) + float(rng.choice([-5, 0, 5]))
                    prob = 1.0 / (1.0 + np.exp((w - prior) / 10.0))
                    made = int(rng.random() < prob)
                    rows.append(
                        {
                            "meet_entry_id": i,
                            "Date": base_date,
                            "split": split,
                            "lift": lift,
                            "attempt_num": slot,
                            "weight_kg": float(w),
                            "strength_mean_kg": prior,
                            "strength_sd_kg": 12.0,
                            "prev_weight_kg": prev_w,
                            "prev_made": 1 if slot > 1 else None,
                            "opener_weight_kg": prior * 0.88 if slot == 3 else None,
                            "opener_made": 1 if slot == 3 else None,
                            "history_typical_best_kg": prior,
                            "Sex": "M" if i % 2 == 0 else "F",
                            "Federation": "CPU" if i % 3 == 0 else "UNSEEN",
                            "made": made,
                        }
                    )
    df = pl.DataFrame(rows)
    train_df = df.filter(pl.col("split") == "train")
    val_df = df.filter(pl.col("split") == "val")
    vocab = build_federation_vocab(train_df, min_attempts=50)

    model = fit_partitioned_attempt_model(
        train_df,
        val_df,
        partition_keys=("attempt_num",),
        context_features=("opener_weight_kg", "opener_made", "sex_code", "federation_code"),
        extra_load_features=("jump_kg", "jump_pct", "weight_over_opener"),
        federation_vocab=vocab,
        boosting_rounds=20,
        num_leaves=15,
        fit_slot_cal=True,
    )
    assert isinstance(model, PartitionedMonotonicModel)
    assert set(model.boosters) == {(1,), (2,), (3,)}

    reloaded = load_monotonic_model(model.to_dict())
    probe = val_df.head(60).drop("made")
    assert np.array_equal(reloaded.predict(probe), model.predict(probe))
    assert np.array_equal(
        reloaded.with_slot_calibration({}).predict(probe),
        model.with_slot_calibration({}).predict(probe),
    )

    # Monotonicity sweep on a fixed state
    sweep = pl.DataFrame(
        {
            "lift": ["deadlift"] * 5,
            "attempt_num": [3] * 5,
            "weight_kg": [180.0, 182.5, 185.0, 187.5, 190.0],
            "strength_mean_kg": [180.0] * 5,
            "strength_sd_kg": [12.0] * 5,
            "prev_weight_kg": [175.0] * 5,
            "prev_made": [1] * 5,
            "opener_weight_kg": [165.0] * 5,
            "opener_made": [1] * 5,
            "history_typical_best_kg": [180.0] * 5,
            "Sex": ["M"] * 5,
            "Federation": ["CPU"] * 5,
        }
    )
    assert np.all(np.diff(model.predict_raw(sweep)) <= 1e-9)
    assert np.all(np.diff(model.predict(sweep)) <= 1e-9)

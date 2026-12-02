"""Regression tests for the frozen attempt-evaluation protocol."""

from datetime import date

import numpy as np
import polars as pl
import pytest

from attempt_lab.eval.attempts import evaluate_attempts, load_candidates, score_probabilities


def test_probability_scores_include_ties_and_bin_endpoints() -> None:
    metrics = score_probabilities(np.array([0, 1, 0, 1]), np.array([0.0, 0.5, 0.5, 1.0]))
    assert metrics == pytest.approx(
        {
            "attempts": 4,
            "make_rate": 0.5,
            "brier_score": 0.125,
            "log_loss": np.log(2) / 2,
            "ece": 0,
            "roc_auc": 0.875,
        }
    )
    assert score_probabilities(np.array([1]), np.array([0.0]))["roc_auc"] is None


def test_load_candidates_update_jump_features_and_respect_previous_outcome() -> None:
    states = pl.DataFrame(
        {
            "meet_entry_id": [1, 2, 3, 4, 5],
            "lift": ["squat"] * 5,
            "attempt_num": [2, 2, 1, 2, 3],
            "weight_kg": [107.5, 107.5, 10.0, 107.5, 107.5],
            "prev_weight_kg": [100.0, 100.0, None, None, 101.0],
            "prev_made": [1, 0, None, None, 1],
        }
    )
    candidates = load_candidates(states)
    minimums = candidates.group_by("meet_entry_id").agg(pl.col("weight_kg").min())
    assert dict(minimums.iter_rows()) == {1: 102.5, 2: 100.0, 3: 2.5, 5: 105.0}
    assert candidates.filter(pl.col("attempt_num") == 1)["jump_pct"].is_null().all()
    follow_ups = candidates.filter(pl.col("attempt_num") > 1)
    assert (follow_ups["jump_kg"] == follow_ups["weight_kg"] - follow_ups["prev_weight_kg"]).all()
    assert (follow_ups["jump_pct"] == follow_ups["jump_kg"] / follow_ups["prev_weight_kg"]).all()


def test_evaluate_attempts_filters_rows_and_counts_only_within_state_increases() -> None:
    scored = pl.DataFrame(
        {
            "meet_entry_id": [1, 2, 3, 4, 5, 6, 7],
            "Date": [date(2023, 1, 1), date(2024, 1, 1), *[date(2025, 1, 1)] * 5],
            "split": ["train", "val", *["test"] * 5],
            "lift": ["squat"] * 7,
            "attempt_num": [2, 1, 2, 2, 3, 2, 2],
            "prev_weight_kg": [100.0, None, 100.0, 100.0, 100.0, 100.0, None],
            "prev_made": [1, None, 1, 1, 0, 1, None],
            "raw_kg": [105.0, 100.0, 105.0, 97.5, None, 100.0, -105.0],
            "is_taken": [True, True, True, True, False, True, True],
            "made": [1, 1, 1, 1, None, 1, 0],
            "is_weight_decrease": [False, False, False, True, False, False, False],
            "is_illegal_repeat_after_make": [False, False, False, True, False, True, False],
        }
    ).with_columns(pl.col("raw_kg").abs().alias("weight_kg"))

    def predict(batches: pl.DataFrame) -> np.ndarray:
        assert "made" not in batches.columns
        assert "raw_kg" not in batches.columns
        return batches.select(
            pl.when(pl.col("attempt_num") == 1)
            .then(0.5)
            .otherwise(pl.col("weight_kg") / 200)
        ).to_series().to_numpy()

    result = evaluate_attempts(scored.lazy(), predict)["splits"]
    assert result["val"]["observed"]["attempts"] == 1
    assert result["val"]["load_sweep"]["pair_violation_rate"] == 0
    assert result["test"]["observed"]["attempts"] == 2
    assert result["test"]["load_sweep"]["states"] == 1
    assert result["test"]["load_sweep"]["adjacent_pairs"] == 7
    assert result["test"]["load_sweep"]["increasing_pairs"] == 7
    assert result["test"]["load_sweep"]["max_probability_increase"] == pytest.approx(2.5 / 200)

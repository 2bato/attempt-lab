"""Shared protocol for scoring attempt predictions and sweeping candidate loads."""

from collections.abc import Callable

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.stats import rankdata

PROTOCOL_VERSION = 1
ECE_BINS = 15
LOAD_STEP_KG = 2.5
SWEEP_HALF_WIDTH_STEPS = 6
SWEEP_STATES_PER_GROUP = 2_000
SWEEP_SEED = 42
MONOTONICITY_TOLERANCE = 1e-9
STATE_GROUP = ["lift", "attempt_num"]

PredictMake = Callable[[pl.DataFrame], NDArray[np.float64]]


def eligible_attempts(attempts: pl.LazyFrame) -> pl.LazyFrame:
    """Keep scored lifts with valid loads, excluding skipped slots and flagged weights."""
    return attempts.filter(
        pl.col("is_taken"),
        pl.col("made").is_in([0, 1]),
        pl.col("weight_kg").is_finite() & (pl.col("weight_kg") > 0),
        ~pl.col("is_weight_decrease"),
        ~pl.col("is_illegal_repeat_after_make"),
    ).drop("raw_kg", "is_taken", "is_weight_decrease", "is_illegal_repeat_after_make")


def _predict(frame: pl.DataFrame, predict_make: PredictMake) -> NDArray[np.float64]:
    probabilities = np.asarray(predict_make(frame), dtype=np.float64)
    if (
        probabilities.shape != (frame.height,)
        or not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError("Expected one finite probability in [0, 1] per attempt")
    return probabilities


def score_probabilities(made: NDArray, probabilities: NDArray[np.float64]) -> dict:
    """Brier, log loss, equal-width ECE, and tie-aware ROC AUC for binary outcomes."""
    errors = probabilities - made
    clipped = np.clip(probabilities, 1e-15, 1 - 1e-15)
    bins = np.minimum((probabilities * ECE_BINS).astype(int), ECE_BINS - 1)
    # Sum absolute differences between prediction and outcome within each bin.
    ece = np.abs(np.bincount(bins, weights=errors, minlength=ECE_BINS)).sum() / made.size

    positives = int(made.sum())
    negatives = made.size - positives
    auc = None
    if positives and negatives:
        positive_ranks = rankdata(probabilities)[made == 1].sum()
        auc = float((positive_ranks - positives * (positives + 1) / 2) / (positives * negatives))

    return {
        "attempts": made.size,
        "make_rate": float(made.mean()),
        "brier_score": float(np.mean(errors**2)),
        "log_loss": float(-np.mean(np.where(made == 1, np.log(clipped), np.log1p(-clipped)))),
        "ece": float(ece),
        "roc_auc": auc,
    }


def load_candidates(states: pl.DataFrame) -> pl.DataFrame:
    """Sample fixed states and build each state's legal 2.5 kg load sweep."""
    previous_weight = pl.col("prev_weight_kg")
    previous_made = pl.col("prev_made")
    offsets = pl.DataFrame({"_step": range(-SWEEP_HALF_WIDTH_STEPS, SWEEP_HALF_WIDTH_STEPS + 1)})

    return (
        states.filter(
            (pl.col("attempt_num") == 1)
            | (previous_weight.is_finite() & (previous_weight > 0) & previous_made.is_in([0, 1]))
        )
        .with_columns(pl.struct("meet_entry_id", *STATE_GROUP).hash(seed=SWEEP_SEED).alias("_hash"))
        .sort("_hash", "meet_entry_id")
        .group_by(STATE_GROUP)
        .head(SWEEP_STATES_PER_GROUP)
        .with_row_index("sweep_id")
        .join(offsets, how="cross")
        .with_columns(
            ((pl.col("weight_kg") / LOAD_STEP_KG).round() + pl.col("_step"))
            .mul(LOAD_STEP_KG)
            .alias("weight_kg")
        )
        .filter(
            pl.col("weight_kg") >= LOAD_STEP_KG,
            (pl.col("attempt_num") == 1)
            | (pl.col("weight_kg") >= previous_weight + LOAD_STEP_KG * previous_made),
        )
        .with_columns((pl.col("weight_kg") - previous_weight).alias("jump_kg"))
        .with_columns((pl.col("jump_kg") / previous_weight).alias("jump_pct"))
        .drop("_step", "_hash")
        .sort("sweep_id", "weight_kg")
    )


def _summarize_sweeps(sweeps: pl.DataFrame) -> dict:
    pairs = int(sweeps["adjacent_pairs"].sum())
    increases = int(sweeps["increasing_pairs"].sum())
    affected = int((sweeps["increasing_pairs"] > 0).sum())
    return {
        "states": sweeps.height,
        "states_with_increase": affected,
        "state_violation_rate": affected / sweeps.height if sweeps.height else None,
        "adjacent_pairs": pairs,
        "increasing_pairs": increases,
        "pair_violation_rate": increases / pairs if pairs else None,
        "max_probability_increase": sweeps["max_probability_increase"].max(),
    }


def _score_sweeps(states: pl.DataFrame, predict_make: PredictMake) -> dict:
    candidates = load_candidates(states)
    probabilities = (
        np.empty(0)
        if candidates.is_empty()
        else _predict(candidates.drop("sweep_id"), predict_make)
    )
    return score_load_sweep(candidates, probabilities)


def score_load_sweep(candidates: pl.DataFrame, probabilities: NDArray[np.float64]) -> dict:
    """Summarize a shared candidate grid with precomputed probabilities."""
    sweeps = (
        candidates.with_columns(pl.Series("probability", probabilities))
        .with_columns(pl.col("probability").diff().over("sweep_id").alias("_increase"))
        .group_by("sweep_id", *STATE_GROUP)
        .agg(
            pl.col("_increase").count().alias("adjacent_pairs"),
            (pl.col("_increase") > MONOTONICITY_TOLERANCE).sum().alias("increasing_pairs"),
            pl.col("_increase").max().clip(lower_bound=0).alias("max_probability_increase"),
        )
        .filter(pl.col("adjacent_pairs") > 0)
    )
    by_group = [
        {"lift": lift, "attempt_num": attempt_num, **_summarize_sweeps(group)}
        for (lift, attempt_num), group in sweeps.sort(STATE_GROUP).group_by(
            STATE_GROUP, maintain_order=True
        )
    ]
    return {**_summarize_sweeps(sweeps), "by_lift_and_attempt": by_group}


def evaluate_attempts(attempts: pl.LazyFrame, predict_make: PredictMake) -> dict:
    """Evaluate both held-out splits using the same filter and model interface."""
    eligible = eligible_attempts(attempts)
    results = {}
    for split in ("val", "test"):
        frame = eligible.filter(pl.col("split") == split).collect()
        if frame.is_empty():
            raise ValueError(f"No eligible attempts in the {split} split")
        states = frame.drop("made", "split")
        probabilities = _predict(states, predict_make)
        results[split] = {
            "date_range": [frame["Date"].min().isoformat(), frame["Date"].max().isoformat()],
            "observed": score_probabilities(frame["made"].to_numpy(), probabilities),
            "load_sweep": _score_sweeps(states, predict_make),
        }
    return {
        "protocol_version": PROTOCOL_VERSION,
        "ece_bins": ECE_BINS,
        "load_step_kg": LOAD_STEP_KG,
        "sweep_half_width_steps": SWEEP_HALF_WIDTH_STEPS,
        "sweep_states_per_group": SWEEP_STATES_PER_GROUP,
        "sweep_seed": SWEEP_SEED,
        "monotonicity_tolerance": MONOTONICITY_TOLERANCE,
        "splits": results,
    }

"""Score hypothetical same-lift paths with the frozen attempt model."""

from collections.abc import Sequence

import numpy as np
import polars as pl

from attempt_lab.models.monotonic import MonotonicAttemptModel
from attempt_lab.planning.lift import Decision

_DYNAMIC_SCHEMA = {
    "attempt_num": pl.Int8,
    "weight_kg": pl.Float64,
    "prev_weight_kg": pl.Float64,
    "prev_made": pl.Int8,
    "opener_weight_kg": pl.Float64,
    "opener_made": pl.Int8,
    "prior_makes_this_lift": pl.Int8,
}


def decision_frame(context: pl.DataFrame, decisions: Sequence[Decision]) -> pl.DataFrame:
    """Build each slot from hypothetical outcomes and frozen pre-lift context."""
    if context.height != 1:
        raise ValueError("Supply one fixed context row for the lift")
    rows = []
    for action in decisions:
        past = action.history
        previous = past[-1] if past else None
        opener = past[0] if len(past) == 2 else None
        rows.append(
            (
                len(past) + 1,
                action.weight_kg,
                previous.weight_kg if previous else None,
                int(previous.made) if previous else None,
                opener.weight_kg if opener else None,
                int(opener.made) if opener else None,
                sum(attempt.made for attempt in past) if past else None,
            )
        )
    branches = pl.DataFrame(rows, schema=_DYNAMIC_SCHEMA, orient="row")
    fixed = context.drop(*_DYNAMIC_SCHEMA, "made", strict=False)
    return branches.join(fixed, how="cross")


def score_lift_decisions(
    model: MonotonicAttemptModel, context: pl.DataFrame, decisions: Sequence[Decision]
) -> np.ndarray:
    return model.predict(decision_frame(context, decisions)) if decisions else np.empty(0)

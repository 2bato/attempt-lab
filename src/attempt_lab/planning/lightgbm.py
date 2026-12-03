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
    n = len(decisions)
    fixed = context.drop(*_DYNAMIC_SCHEMA, "made", strict=False)
    if n == 0:
        branches = pl.DataFrame(schema=_DYNAMIC_SCHEMA)
        return pl.concat([branches, fixed.clear()], how="horizontal_extend")

    attempt_num: list[int] = [0] * n
    weight_kg: list[float] = [0.0] * n
    prev_weight_kg: list[float | None] = [None] * n
    prev_made: list[int | None] = [None] * n
    opener_weight_kg: list[float | None] = [None] * n
    opener_made: list[int | None] = [None] * n
    prior_makes: list[int | None] = [None] * n

    for idx, action in enumerate(decisions):
        past = action.history
        n_past = len(past)
        attempt_num[idx] = n_past + 1
        weight_kg[idx] = action.weight_kg
        if n_past:
            previous = past[-1]
            prev_weight_kg[idx] = previous.weight_kg
            prev_made[idx] = int(previous.made)
            prior_makes[idx] = sum(int(a.made) for a in past)
            if n_past == 2:
                opener = past[0]
                opener_weight_kg[idx] = opener.weight_kg
                opener_made[idx] = int(opener.made)

    branches = pl.DataFrame(
        {
            "attempt_num": pl.Series(attempt_num, dtype=pl.Int8),
            "weight_kg": pl.Series(weight_kg, dtype=pl.Float64),
            "prev_weight_kg": pl.Series(prev_weight_kg, dtype=pl.Float64),
            "prev_made": pl.Series(prev_made, dtype=pl.Int8),
            "opener_weight_kg": pl.Series(opener_weight_kg, dtype=pl.Float64),
            "opener_made": pl.Series(opener_made, dtype=pl.Int8),
            "prior_makes_this_lift": pl.Series(prior_makes, dtype=pl.Int8),
        }
    )
    repeated = fixed.select(pl.all().repeat_by(n).explode(empty_as_null=True))
    return pl.concat([branches, repeated], how="horizontal_extend")


def score_lift_decisions(
    model: MonotonicAttemptModel, context: pl.DataFrame, decisions: Sequence[Decision]
) -> np.ndarray:
    return model.predict(decision_frame(context, decisions)) if decisions else np.empty(0)

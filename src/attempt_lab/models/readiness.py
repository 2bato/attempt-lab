"""Estimate a common meet-day form adjustment using earlier attempts across lifts."""

import numpy as np
import polars as pl
from scipy.special import roots_hermitenorm

from attempt_lab.config import LIFTS

READINESS_SD = 0.65
QUADRATURE_ORDER = 9
READINESS_FEATURES = ("meet_readiness_log_odds", "meet_readiness_sd")
ATTEMPT_ID = ("meet_entry_id", "lift", "attempt_num")


def meet_readiness_features(attempts: pl.LazyFrame, expected: pl.LazyFrame) -> pl.LazyFrame:
    """Update the shared log-odds offset with evidence strictly before each attempt."""
    nodes, weights = roots_hermitenorm(QUADRATURE_ORDER)
    nodes = nodes * READINESS_SD
    log_weights = np.log(weights / weights.sum())
    base = pl.col("expected_make").clip(0.001, 0.999)
    base_logit = base.log() - (1 - base).log()
    made = pl.col("made")
    rows = (
        attempts.select(*ATTEMPT_ID, "made")
        .join(
            expected.select(*ATTEMPT_ID, "expected_make"), on=ATTEMPT_ID, how="left", validate="1:1"
        )
        .with_columns(
            (
                pl.col("lift").cast(pl.Enum(LIFTS)).to_physical().cast(pl.Int16) * 3
                + pl.col("attempt_num")
            ).alias("_order")
        )
    )
    posterior_weights = []
    for idx, (node, log_weight) in enumerate(zip(nodes, log_weights, strict=True)):
        logit = base_logit + float(node)
        evidence = (
            pl.when(made.is_in([0, 1])).then(made * logit - (1 + logit.exp()).log()).fill_null(0)
        )
        past = evidence.cum_sum().shift(1).over("meet_entry_id", order_by="_order").fill_null(0)
        posterior_weights.append((past + float(log_weight)).exp().alias(f"_posterior_{idx}"))
    rows = rows.with_columns(posterior_weights)
    weights = [pl.col(f"_posterior_{idx}") for idx in range(QUADRATURE_ORDER)]
    total = pl.sum_horizontal(weights)
    mean = pl.sum_horizontal(w * float(n) for w, n in zip(weights, nodes, strict=True)) / total
    square_mean = (
        pl.sum_horizontal(w * float(n * n) for w, n in zip(weights, nodes, strict=True)) / total
    )
    return rows.select(
        *ATTEMPT_ID,
        mean.alias(READINESS_FEATURES[0]),
        (square_mean - mean**2).clip(lower_bound=0).sqrt().alias(READINESS_FEATURES[1]),
    )

"""Monotone smooth load-response blending and upper-tail sparse-support correction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit, logit

from attempt_lab.models.monotonic import PROBABILITY_FLOOR, MonotonicAttemptModel
from attempt_lab.models.smooth_response import SmoothAttemptModel
from attempt_lab.models.weight_choice import jump_classes
from attempt_lab.planning.support import JumpChoice, OpenerSupport

DEFAULT_OPENER_TAIL_THRESHOLD = 0.05
DEFAULT_LATER_TAIL_THRESHOLD = 0.05


def upper_tail_jump_support(frame: pl.DataFrame, jumps: JumpChoice) -> NDArray[np.float64]:
    """Cumulative probability of choosing a jump band at least as heavy as candidate weight."""
    if frame.is_empty():
        return np.empty(0, dtype=np.float64)
    prev_w = frame["prev_weight_kg"].to_numpy()
    prev_m = frame["prev_made"].to_numpy()
    w = frame["weight_kg"].to_numpy()
    valid = (
        np.isfinite(prev_w)
        & (prev_w > 0)
        & np.isin(prev_m, [0, 1])
        & np.isfinite(w)
        & (w >= prev_w)
        & ~((w == prev_w) & (prev_m == 1))
    )
    result = np.ones(frame.height, dtype=np.float64)
    if not valid.any():
        return result
    sub = frame.filter(pl.Series(valid))
    probs = jumps.predict(sub)
    # Sum probabilities from the candidate's band up through ">10%": non-increasing in weight.
    survival = np.cumsum(probs[:, ::-1], axis=1)[:, ::-1]
    classes = jump_classes(sub)
    result[valid] = np.clip(survival[np.arange(sub.height), classes], PROBABILITY_FLOOR, 1.0)
    return result


def upper_tail_support(
    frame: pl.DataFrame, openers: OpenerSupport, jumps: JumpChoice
) -> NDArray[np.float64]:
    """Upper-tail choice support across openers and follow-up attempts."""
    if frame.is_empty():
        return np.empty(0, dtype=np.float64)
    is_opener = (frame["attempt_num"] == 1).to_numpy()
    result = np.ones(frame.height, dtype=np.float64)
    if is_opener.any():
        tails = openers.upper_tail(frame.filter(pl.Series(is_opener)))
        result[is_opener] = np.where(
            np.isfinite(tails), np.clip(tails, PROBABILITY_FLOOR, 1.0), 1.0
        )
    if (~is_opener).any():
        result[~is_opener] = upper_tail_jump_support(frame.filter(pl.Series(~is_opener)), jumps)
    return result


@dataclass(frozen=True)
class SparseMonotoneScorer:
    """Convex smooth log-odds blend plus upper-tail sparse-support penalty."""

    base_model: MonotonicAttemptModel
    smooth_model: SmoothAttemptModel
    openers: OpenerSupport
    jumps: JumpChoice
    smooth_alpha: float
    opener_tail_beta: float = 0.0
    later_tail_beta: float = 0.0
    opener_tail_threshold: float = DEFAULT_OPENER_TAIL_THRESHOLD
    later_tail_threshold: float = DEFAULT_LATER_TAIL_THRESHOLD

    def __post_init__(self) -> None:
        if not (0.0 <= self.smooth_alpha <= 1.0):
            raise ValueError("smooth_alpha must lie in [0, 1]")
        if self.opener_tail_beta < 0.0 or self.later_tail_beta < 0.0:
            raise ValueError("Tail penalties must be nonnegative")
        if self.opener_tail_threshold <= 0.0 or self.later_tail_threshold <= 0.0:
            raise ValueError("Tail thresholds must be positive")

    def predict(self, frame: pl.DataFrame) -> NDArray[np.float64]:
        if frame.is_empty():
            return np.empty(0, dtype=np.float64)
        base_p = np.clip(self.base_model.predict(frame), PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)
        smooth_p = np.clip(
            self.smooth_model.predict(frame), PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR
        )
        base_logit = logit(base_p)
        smooth_logit = logit(smooth_p)
        blended = (1.0 - self.smooth_alpha) * base_logit + self.smooth_alpha * smooth_logit

        if self.opener_tail_beta > 0.0 or self.later_tail_beta > 0.0:
            u = upper_tail_support(frame, self.openers, self.jumps)
            is_opener = (frame["attempt_num"] == 1).to_numpy()
            if self.opener_tail_beta > 0.0 and is_opener.any():
                blended[is_opener] -= self.opener_tail_beta * np.maximum(
                    0.0, -np.log(u[is_opener] / self.opener_tail_threshold)
                )
            if self.later_tail_beta > 0.0 and (~is_opener).any():
                blended[~is_opener] -= self.later_tail_beta * np.maximum(
                    0.0, -np.log(u[~is_opener] / self.later_tail_threshold)
                )

        return np.clip(expit(blended), PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)


def fit_sparse_correction(
    val_frame: pl.DataFrame,
    base_model: MonotonicAttemptModel,
    smooth_model: SmoothAttemptModel,
    openers: OpenerSupport,
    jumps: JumpChoice,
    *,
    allow_tail_penalty: bool = True,
    opener_tail_threshold: float = DEFAULT_OPENER_TAIL_THRESHOLD,
    later_tail_threshold: float = DEFAULT_LATER_TAIL_THRESHOLD,
    min_smooth_alpha: float = 0.02,
    max_smooth_alpha: float = 0.50,
) -> SparseMonotoneScorer:
    """Fit smooth blend and upper-tail sparse penalty parameters on validation log loss."""
    made = val_frame["made"].to_numpy().astype(np.float64)
    base_logit = logit(
        np.clip(base_model.predict(val_frame), PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)
    )
    smooth_logit = logit(
        np.clip(smooth_model.predict(val_frame), PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)
    )
    is_opener = (val_frame["attempt_num"] == 1).to_numpy()
    u = upper_tail_support(val_frame, openers, jumps)
    opener_excess = np.where(
        is_opener, np.maximum(0.0, -np.log(u / opener_tail_threshold)), 0.0
    )
    later_excess = np.where(
        ~is_opener, np.maximum(0.0, -np.log(u / later_tail_threshold)), 0.0
    )

    def _loss(params: NDArray[np.float64]) -> float:
        alpha = float(params[0])
        b_open = float(params[1]) if allow_tail_penalty else 0.0
        b_later = float(params[2]) if allow_tail_penalty else 0.0
        z = (1.0 - alpha) * base_logit + alpha * smooth_logit
        if allow_tail_penalty:
            z = z - b_open * opener_excess - b_later * later_excess
        # Numerically stable binary cross-entropy: softplus(z) - y * z
        return float(np.mean(np.logaddexp(0.0, z) - made * z))

    if allow_tail_penalty:
        x0 = np.array([max(0.10, min_smooth_alpha), 0.05, 0.05])
        bounds = [(min_smooth_alpha, max_smooth_alpha), (0.0, 2.0), (0.0, 2.0)]
    else:
        x0 = np.array([max(0.10, min_smooth_alpha)])
        bounds = [(min_smooth_alpha, max_smooth_alpha)]

    opt = minimize(_loss, x0=x0, method="L-BFGS-B", bounds=bounds)
    alpha = float(opt.x[0])
    b_open = float(opt.x[1]) if allow_tail_penalty else 0.0
    b_later = float(opt.x[2]) if allow_tail_penalty else 0.0
    return SparseMonotoneScorer(
        base_model=base_model,
        smooth_model=smooth_model,
        openers=openers,
        jumps=jumps,
        smooth_alpha=alpha,
        opener_tail_beta=b_open,
        later_tail_beta=b_later,
        opener_tail_threshold=opener_tail_threshold,
        later_tail_threshold=later_tail_threshold,
    )

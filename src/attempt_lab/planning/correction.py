"""Monotone smooth load-response blending and upper-tail sparse-support correction."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator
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
    openers: OpenerSupport | None = None
    jumps: JumpChoice | None = None
    smooth_alpha: float = 0.02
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
        if (self.opener_tail_beta > 0.0 or self.later_tail_beta > 0.0) and (
            self.openers is None or self.jumps is None
        ):
            raise ValueError("Support models are required when tail penalties are positive")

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
            assert self.openers is not None and self.jumps is not None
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


def load_smooth_blend_scorer(
    processed_dir: Path,
    base_model: MonotonicAttemptModel,
    *,
    smooth_alpha: float = 0.02,
) -> SparseMonotoneScorer:
    """Load the monotone spline companion model and wrap base_model in smooth_blend."""
    with open(processed_dir / "model_alternatives_models.json", encoding="utf-8") as handle:
        bundle = json.load(handle)
    smooth_model = SmoothAttemptModel.from_dict(bundle["models"]["monotone_spline"])
    return SparseMonotoneScorer(
        base_model=base_model,
        smooth_model=smooth_model,
        smooth_alpha=smooth_alpha,
    )


def predict_anchored_smooth(
    row: pl.DataFrame,
    weights: Sequence[float] | NDArray[np.float64],
    scorer: SparseMonotoneScorer,
    *,
    step_kg: float = 2.5,
) -> NDArray[np.float64]:
    """Score arbitrary loads while interpolating off-grid weights from fixed local stencils."""
    if row.height != 1:
        raise ValueError("predict_anchored_smooth expects a single-row state frame")
    w_arr = np.asarray(weights, dtype=np.float64)
    if w_arr.size == 0:
        return np.empty(0, dtype=np.float64)

    base_state = row.drop("weight_kg", "made") if "made" in row.columns else row.drop("weight_kg")
    is_on_grid = np.abs(w_arr - np.round(w_arr / step_kg) * step_kg) <= 1e-9
    if np.all(is_on_grid):
        unique_w, inverse = np.unique(w_arr, return_inverse=True)
        grid = base_state.join(pl.DataFrame({"weight_kg": unique_w.tolist()}), how="cross")
        return scorer.predict(grid)[inverse]

    prev_w = row["prev_weight_kg"].item() if "prev_weight_kg" in row.columns else None
    prev_m = row["prev_made"].item() if "prev_made" in row.columns else None
    has_prev = prev_w is not None and np.isfinite(prev_w) and prev_m is not None
    if has_prev:
        min_legal = float(prev_w) if int(prev_m) == 0 else float(prev_w) + step_kg
        legal_floor = round(float(prev_w) if int(prev_m) == 0 else float(prev_w) + 0.5, 6)

    def _stencil_for(w: float) -> tuple[float, ...]:
        a = round(math.floor(w / step_kg) * step_kg, 6)
        pts = [round(a + k * step_kg, 6) for k in (-1, 0, 1, 2)]
        if has_prev:
            pts = [p for p in pts if p >= min_legal - 1e-9]
            if a < min_legal - 1e-9:
                floor_pt = legal_floor if w >= legal_floor - 1e-9 else round(w, 6)
                pts.append(floor_pt)
        return tuple(sorted(set(pts)))

    needed: set[float] = set()
    stencils: dict[tuple[float, ...], list[int]] = {}
    for idx, (w_val, on_g) in enumerate(zip(w_arr.tolist(), is_on_grid.tolist(), strict=True)):
        if on_g:
            needed.add(round(w_val, 6))
        else:
            st = _stencil_for(w_val)
            needed.update(st)
            stencils.setdefault(st, []).append(idx)

    anchor_list = sorted(needed)
    grid = base_state.join(pl.DataFrame({"weight_kg": anchor_list}), how="cross")
    raw_p = np.clip(scorer.predict(grid), PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)
    anchor_probs = dict(zip(anchor_list, raw_p.tolist(), strict=True))

    out = np.empty_like(w_arr, dtype=np.float64)
    for idx, (w_val, on_g) in enumerate(zip(w_arr.tolist(), is_on_grid.tolist(), strict=True)):
        if on_g:
            out[idx] = anchor_probs[round(w_val, 6)]

    for st, idxs in stencils.items():
        p_st = np.minimum.accumulate(np.array([anchor_probs[pt] for pt in st], dtype=np.float64))
        if len(st) < 2:
            out[idxs] = float(p_st[0])
            continue
        pchip = PchipInterpolator(np.asarray(st, dtype=np.float64), logit(p_st))
        sub_p = np.clip(expit(pchip(w_arr[idxs])), PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)
        out[idxs] = sub_p

    return out

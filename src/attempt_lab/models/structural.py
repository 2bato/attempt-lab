"""A Gaussian meet-day capacity model with updates from earlier attempts."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.special import log_ndtr, logsumexp, ndtr, roots_hermitenorm

from attempt_lab.config import LIFTS
from attempt_lab.models.monotonic import IsotonicCalibration

QUADRATURE_ORDER = 64
BATCH_SIZE = 8_192
MODEL_FORMAT_VERSION = 1
STATE_COLUMNS = [
    "strength_mean_kg",
    "strength_sd_kg",
    "weight_kg",
    "prev_weight_kg",
    "prev_made",
    "opener_weight_kg",
    "opener_made",
]
NODES, _WEIGHTS = roots_hermitenorm(QUADRATURE_ORDER)
LOG_WEIGHTS = np.log(_WEIGHTS / np.sqrt(2 * np.pi))


@dataclass(frozen=True)
class CapacityParameters:
    location_scale: float
    prior_sd_scale: float
    execution_noise_fraction: float


def capacity_probabilities(
    states: NDArray[np.float64],
    parameters: CapacityParameters,
    *,
    update: bool = True,
) -> NDArray[np.float64]:
    """Predict a candidate's make probability while holding the evidence fixed."""
    probabilities = np.empty(len(states), dtype=np.float64)
    for start in range(0, len(states), BATCH_SIZE):
        batch = states[start : start + BATCH_SIZE]
        probabilities[start : start + len(batch)] = _predict_batch(batch, parameters, update)
    return probabilities


def _predict_batch(
    batch: NDArray[np.float64], parameters: CapacityParameters, update: bool
) -> NDArray[np.float64]:
    mean, spread, load, prev_load, prev_made, opener_load, opener_made = batch.T
    location = mean * parameters.location_scale
    capacity_sd = spread * parameters.prior_sd_scale
    noise = mean * parameters.execution_noise_fraction
    probabilities = ndtr((location - load) / np.hypot(capacity_sd, noise))
    if not update:
        return probabilities

    previous = np.isfinite(prev_load) & (prev_load > 0) & np.isin(prev_made, [0, 1])
    opener = np.isfinite(opener_load) & (opener_load > 0) & np.isin(opener_made, [0, 1])
    conditioned = previous | opener
    if not conditioned.any():
        return probabilities

    nodes = location[conditioned, None] + capacity_sd[conditioned, None] * NODES
    noise = noise[conditioned, None]
    log_posterior = np.broadcast_to(LOG_WEIGHTS, nodes.shape).copy()
    for observed, weight, made in (
        (previous, prev_load, prev_made),
        (opener, opener_load, opener_made),
    ):
        known = observed[conditioned]
        if known.any():
            sign = 2 * made[observed, None] - 1
            log_posterior[known] += log_ndtr(
                sign * (nodes[known] - weight[observed, None]) / noise[known]
            )

    posterior = np.exp(log_posterior - logsumexp(log_posterior, axis=1, keepdims=True))
    next_make = ndtr((nodes - load[conditioned, None]) / noise)
    probabilities[conditioned] = np.clip(np.sum(posterior * next_make, axis=1), 0, 1)
    return probabilities


def state_matrix(frame: pl.DataFrame) -> NDArray[np.float64]:
    matrix = frame.select(pl.col(STATE_COLUMNS).cast(pl.Float64)).to_numpy()
    core = matrix[:, :3]
    if not np.isfinite(core).all() or (core <= 0).any():
        raise ValueError("Capacity predictions require positive, finite strength priors and loads")
    return matrix


@dataclass(frozen=True)
class StructuralAttemptModel:
    parameters: dict[str, CapacityParameters]
    calibration: IsotonicCalibration | None = None

    def predict_raw(self, frame: pl.DataFrame, *, update: bool = True) -> NDArray[np.float64]:
        data = state_matrix(frame)
        lift_codes = frame["lift"].cast(pl.Enum(LIFTS)).to_physical()
        if lift_codes.null_count():
            raise ValueError("Capacity predictions require a lift")
        lifts = lift_codes.to_numpy()
        predictions = np.empty(frame.height, dtype=np.float64)
        for code, lift in enumerate(LIFTS):
            rows = lifts == code
            if rows.any():
                predictions[rows] = capacity_probabilities(
                    data[rows], self.parameters[lift], update=update
                )
        return predictions

    def predict(self, frame: pl.DataFrame) -> NDArray[np.float64]:
        raw = self.predict_raw(frame)
        return raw if self.calibration is None else self.calibration.predict(raw)

    def to_dict(self) -> dict:
        return {
            "format_version": MODEL_FORMAT_VERSION,
            "quadrature_order": QUADRATURE_ORDER,
            "parameters": {lift: asdict(value) for lift, value in self.parameters.items()},
            "calibration": None
            if self.calibration is None
            else {
                "score_knots": self.calibration.scores.tolist(),
                "calibrated_probabilities": self.calibration.probabilities.tolist(),
            },
        }

    @classmethod
    def from_dict(cls, saved: dict) -> StructuralAttemptModel:
        if (
            saved["format_version"] != MODEL_FORMAT_VERSION
            or saved["quadrature_order"] != QUADRATURE_ORDER
        ):
            raise ValueError("Unsupported structural model format")
        calibration = saved["calibration"]
        return cls(
            {
                lift: CapacityParameters(**parameters)
                for lift, parameters in saved["parameters"].items()
            },
            None
            if calibration is None
            else IsotonicCalibration(
                np.asarray(calibration["score_knots"], dtype=np.float64),
                np.asarray(calibration["calibrated_probabilities"], dtype=np.float64),
            ),
        )

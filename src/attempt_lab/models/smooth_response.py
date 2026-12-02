"""A smooth logistic load curve with a learned, load-independent attempt state."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit

from attempt_lab.config import LIFTS
from attempt_lab.models.monotonic import (
    ALL_MONOTONE_CONSTRAINTS,
    CATEGORICAL_FEATURES,
    PARAMETERS,
    attempt_features,
)

if TYPE_CHECKING:
    from lightgbm import Booster

MODEL_FORMAT_VERSION = 1
STATE_TREES = 300
STATE_LEAVES = 31
CURVE_RIDGE = 32.0
MIN_SLOPE = 1e-6
NUM_SLOTS = 3
NUM_PREVIOUS_OUTCOMES = 3
NUM_GROUPS = len(LIFTS) * NUM_SLOTS * NUM_PREVIOUS_OUTCOMES
LOAD_FEATURES = {name for name, constraint in ALL_MONOTONE_CONSTRAINTS.items() if constraint == -1}


def _group_indices(frame: pl.DataFrame) -> NDArray[np.int64]:
    lift = frame["lift"].cast(pl.Enum(LIFTS)).to_physical().cast(pl.Int64)
    slot = frame["attempt_num"].cast(pl.Int64)
    if lift.null_count() or not slot.is_between(1, NUM_SLOTS).fill_null(False).all():
        raise ValueError("A load curve requires a known lift and attempt number from one to three")
    previous = frame["prev_made"].cast(pl.Int64).fill_null(-1).to_numpy()
    slot_index = slot.to_numpy() - 1
    previous_index = np.where((slot_index > 0) & np.isin(previous, [0, 1]), previous + 1, 0)
    return (lift.to_numpy() * NUM_SLOTS + slot_index) * NUM_PREVIOUS_OUTCOMES + previous_index


def _fit_logit(
    x: NDArray[np.float64],
    made: NDArray,
    *,
    offset: NDArray[np.float64] | float = 0.0,
    center: Sequence[float] = (0.0, 1.0),
    ridge: float = 1.0,
) -> tuple[float, float]:
    """Fit an intercept and positive slope with optional log-odds offsets."""
    target = np.asarray(center, dtype=np.float64)

    def loss_and_gradient(params: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        logits = offset + params[0] + params[1] * x
        deviations = params - target
        errors = expit(logits) - made
        loss = np.logaddexp(0, logits) - made * logits
        gradient = np.array([errors.sum(), np.dot(errors, x)]) + ridge * deviations
        return float((loss.sum() + 0.5 * ridge * np.dot(deviations, deviations)) / x.size), (
            gradient / x.size
        )

    result = minimize(
        loss_and_gradient,
        target,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None), (MIN_SLOPE, None)],
        options={"gtol": 1e-8},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"Logistic curve fit failed: {result.message}")
    return float(result.x[0]), float(result.x[1])


def _fit_group_curves(
    x: NDArray[np.float64],
    made: NDArray,
    groups: NDArray[np.int64],
    offset: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Pool sparse previous-outcome groups toward their lift and attempt slot."""
    curves = np.empty((NUM_GROUPS, 2))
    slot_indices = groups // NUM_PREVIOUS_OUTCOMES
    pooled = _fit_logit(x, made, offset=offset, ridge=CURVE_RIDGE)
    for slot_group in range(NUM_GROUPS // NUM_PREVIOUS_OUTCOMES):
        in_slot = slot_indices == slot_group
        slot_fit = (
            _fit_logit(
                x[in_slot], made[in_slot], offset=offset[in_slot], center=pooled, ridge=CURVE_RIDGE
            )
            if in_slot.any()
            else pooled
        )
        for group in range(
            slot_group * NUM_PREVIOUS_OUTCOMES, (slot_group + 1) * NUM_PREVIOUS_OUTCOMES
        ):
            rows = groups == group
            if not rows.any() or np.array_equal(rows, in_slot):
                curves[group] = slot_fit
            else:
                curves[group] = _fit_logit(
                    x[rows], made[rows], offset=offset[rows], center=slot_fit, ridge=CURVE_RIDGE
                )
    return curves


@dataclass(frozen=True)
class SmoothAttemptModel:
    state_booster: Booster
    group_curves: NDArray[np.float64]
    federation_vocab: tuple[str, ...]
    calibration: tuple[float, float] = (0.0, 1.0)

    def __post_init__(self) -> None:
        if LOAD_FEATURES.intersection(self.state_booster.feature_name()):
            raise ValueError("The smooth model's state booster cannot depend on the candidate load")
        if (
            self.group_curves.shape != (NUM_GROUPS, 2)
            or not np.isfinite(self.group_curves).all()
            or (self.group_curves[:, 1] <= 0).any()
            or not np.isfinite(self.calibration).all()
            or self.calibration[1] <= 0
        ):
            raise ValueError("Smooth response parameters must be finite with positive slopes")

    def predict_logit(self, frame: pl.DataFrame) -> NDArray[np.float64]:
        state_features = self.state_booster.feature_name()
        features = attempt_features(frame, [*state_features, "load_z"], self.federation_vocab)
        state = self.state_booster.predict(
            features.select(state_features).to_numpy(),
            raw_score=True,
            num_threads=PARAMETERS["num_threads"],
        )
        intercept, slope = self.group_curves[_group_indices(frame)].T
        return state + intercept - slope * features["load_z"].to_numpy()

    def predict_raw(self, frame: pl.DataFrame) -> NDArray[np.float64]:
        return expit(self.predict_logit(frame))

    def predict(self, frame: pl.DataFrame) -> NDArray[np.float64]:
        intercept, slope = self.calibration
        return expit(intercept + slope * self.predict_logit(frame))

    def to_dict(self) -> dict:
        return {
            "format_version": MODEL_FORMAT_VERSION,
            "model_type": "smooth_logistic_load_response",
            "state_booster": self.state_booster.model_to_string(),
            "group_curves": self.group_curves.tolist(),
            "calibration": list(self.calibration),
            "federation_vocab": list(self.federation_vocab),
        }

    @classmethod
    def from_dict(cls, saved: dict) -> SmoothAttemptModel:
        import lightgbm as lgb

        if (
            saved["format_version"] != MODEL_FORMAT_VERSION
            or saved["model_type"] != "smooth_logistic_load_response"
        ):
            raise ValueError("Unsupported smooth attempt model format")
        return cls(
            lgb.Booster(model_str=saved["state_booster"]),
            np.asarray(saved["group_curves"], dtype=np.float64),
            tuple(saved["federation_vocab"]),
            tuple(saved["calibration"]),
        )


def fit_smooth_calibration(logits: NDArray[np.float64], made: NDArray) -> tuple[float, float]:
    if not made.size or made.min() == made.max():
        raise ValueError("Smooth calibration requires made and missed attempts")
    return _fit_logit(logits, made)


def fit_smooth_attempt_model(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    *,
    state_features: Sequence[str],
    federation_vocab: tuple[str, ...],
    boosting_rounds: int = STATE_TREES,
) -> SmoothAttemptModel:
    """Fit group curves, learn state corrections, and refit curves given those corrections."""
    import lightgbm as lgb

    if train["made"].n_unique() != 2 or LOAD_FEATURES.intersection(state_features):
        raise ValueError("Smooth training requires both outcomes and load-independent state inputs")
    features = attempt_features(train, [*state_features, "load_z"], federation_vocab)
    made = train["made"].to_numpy()
    x = -features["load_z"].to_numpy()
    groups = _group_indices(train)
    initial = _fit_group_curves(x, made, groups, np.zeros_like(x))
    intercept, slope = initial[groups].T
    matrix = features.select(state_features).to_numpy()
    dataset = lgb.Dataset(
        matrix,
        label=made,
        init_score=intercept + slope * x,
        feature_name=list(state_features),
        categorical_feature=[name for name in CATEGORICAL_FEATURES if name in state_features],
    )
    params = {name: value for name, value in PARAMETERS.items() if not name.startswith("monotone_")}
    booster = lgb.train(
        {
            **params,
            "learning_rate": 0.03,
            "num_leaves": STATE_LEAVES,
            "feature_fraction": 0.8,
            "lambda_l2": 5.0,
            "boost_from_average": False,
        },
        dataset,
        num_boost_round=boosting_rounds,
    )
    state_offsets = booster.predict(matrix, raw_score=True, num_threads=PARAMETERS["num_threads"])
    curves = _fit_group_curves(x, made, groups, state_offsets)
    model = SmoothAttemptModel(booster, curves, federation_vocab)
    return replace(
        model,
        calibration=fit_smooth_calibration(
            model.predict_logit(validation), validation["made"].to_numpy()
        ),
    )

"""Calibrated attempt predictions with a non-increasing load response."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.optimize import isotonic_regression

from attempt_lab.config import LIFTS

if TYPE_CHECKING:
    from lightgbm import Booster

FEATURE_CONSTRAINTS = {
    "weight_kg": -1,
    "weight_over_prior": -1,
    "load_z": -1,
    "strength_mean_kg": 0,
    "strength_sd_kg": 0,
    "prev_weight_kg": 0,
    "prev_made": 0,
    "attempt_num": 0,
    "lift": 0,
}
BOOSTING_ROUNDS = 150
PROBABILITY_FLOOR = 1e-6
MODEL_FORMAT_VERSION = 1
PARAMETERS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "monotone_constraints": list(FEATURE_CONSTRAINTS.values()),
    "monotone_constraints_method": "basic",
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
    "seed": 42,
    "verbosity": -1,
}


def attempt_features(
    frame: pl.DataFrame, feature_names: Sequence[str] | None = None
) -> pl.DataFrame:
    """Compute every load-dependent feature from the candidate load and fixed prior."""
    weight = pl.col("weight_kg")
    mean = pl.col("strength_mean_kg")
    sd = pl.col("strength_sd_kg")
    valid = ((mean > 0) & mean.is_finite() & (sd > 0) & sd.is_finite()).fill_null(False)
    if not frame.select(valid.all()).item():
        raise ValueError("Every attempt needs a finite, positive strength prior mean and spread")
    return frame.with_columns(
        (weight / mean).alias("weight_over_prior"),
        ((weight - mean) / sd).alias("load_z"),
        pl.col("lift").cast(pl.Enum(LIFTS)).to_physical(),
    ).select(*(FEATURE_CONSTRAINTS if feature_names is None else feature_names))


@dataclass(frozen=True)
class IsotonicCalibration:
    scores: NDArray[np.float64]
    probabilities: NDArray[np.float64]

    @classmethod
    def fit(cls, scores: NDArray[np.float64], made: NDArray) -> IsotonicCalibration:
        """Pool tied scores before fitting a non-decreasing calibration curve."""
        if scores.size == 0:
            raise ValueError("Calibration requires at least one attempt")
        knots, indices, counts = np.unique(scores, return_inverse=True, return_counts=True)
        make_rate = np.bincount(indices, weights=made) / counts
        fitted = np.clip(
            isotonic_regression(make_rate, weights=counts).x,
            PROBABILITY_FLOOR,
            1 - PROBABILITY_FLOOR,
        )
        # Endpoints of a flat segment preserve interpolation without its interior knots.
        changes = fitted[1:] != fitted[:-1]
        keep = np.r_[True, changes] | np.r_[changes, True]
        return cls(knots[keep], fitted[keep])

    def predict(self, scores: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.interp(scores, self.scores, self.probabilities)

    def to_dict(self) -> dict:
        return {
            "score_knots": self.scores.tolist(),
            "calibrated_probabilities": self.probabilities.tolist(),
        }

    @classmethod
    def from_dict(cls, saved: dict) -> IsotonicCalibration:
        return cls(
            np.asarray(saved["score_knots"], dtype=np.float64),
            np.asarray(saved["calibrated_probabilities"], dtype=np.float64),
        )


def fit_slot_calibrations(scored: pl.DataFrame) -> dict[tuple[str, int], IsotonicCalibration]:
    """Fit maps for slots with both outcomes, leaving other slots to the pooled map."""
    return {
        (lift, attempt_num): IsotonicCalibration.fit(
            group["raw_probability"].to_numpy(), group["made"].to_numpy()
        )
        for (lift, attempt_num), group in scored.group_by("lift", "attempt_num")
        if group["made"].n_unique() == 2
    }


@dataclass(frozen=True)
class MonotonicAttemptModel:
    booster: Booster
    calibration: IsotonicCalibration
    slot_calibration: dict[tuple[str, int], IsotonicCalibration] = field(default_factory=dict)

    def predict_raw(self, frame: pl.DataFrame) -> NDArray[np.float64]:
        return self.booster.predict(
            attempt_features(frame, self.booster.feature_name()).to_numpy(),
            num_threads=PARAMETERS["num_threads"],
        )

    def calibrate(self, frame: pl.DataFrame, raw: NDArray[np.float64]) -> NDArray[np.float64]:
        probabilities = self.calibration.predict(raw)
        if self.slot_calibration:
            lifts = frame["lift"].to_numpy()
            slots = frame["attempt_num"].to_numpy()
            for (lift, slot), calibration in self.slot_calibration.items():
                rows = (lifts == lift) & (slots == slot)
                probabilities[rows] = calibration.predict(raw[rows])
        return probabilities

    def predict(self, frame: pl.DataFrame) -> NDArray[np.float64]:
        return self.calibrate(frame, self.predict_raw(frame))

    def to_dict(self) -> dict:
        saved = {
            "format_version": MODEL_FORMAT_VERSION,
            "booster": self.booster.model_to_string(),
            **self.calibration.to_dict(),
        }
        if self.slot_calibration:
            saved["slot_calibration"] = [
                {"lift": lift, "attempt_num": attempt_num, **calibration.to_dict()}
                for (lift, attempt_num), calibration in sorted(self.slot_calibration.items())
            ]
        return saved

    @classmethod
    def from_dict(cls, saved: dict) -> MonotonicAttemptModel:
        import lightgbm as lgb

        if saved["format_version"] != MODEL_FORMAT_VERSION:
            raise ValueError(f"Unsupported attempt model version {saved['format_version']}")
        return cls(
            lgb.Booster(model_str=saved["booster"]),
            IsotonicCalibration.from_dict(saved),
            {
                (group["lift"], group["attempt_num"]): IsotonicCalibration.from_dict(group)
                for group in saved.get("slot_calibration", [])
            },
        )


def fit_attempt_model(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    *,
    context_features: tuple[str, ...] = (),
    boosting_rounds: int = BOOSTING_ROUNDS,
    num_leaves: int = PARAMETERS["num_leaves"],
) -> MonotonicAttemptModel:
    """Fit the constrained booster on training attempts and calibrate on validation."""
    import lightgbm as lgb

    if train["made"].n_unique() != 2 or validation["made"].n_unique() != 2:
        raise ValueError("Training and validation each require both made and missed attempts")
    constraints = FEATURE_CONSTRAINTS | {
        name: 0 for name in context_features if name not in FEATURE_CONSTRAINTS
    }
    feature_names = list(constraints)
    parameters = {
        **PARAMETERS,
        "num_leaves": num_leaves,
        "monotone_constraints": list(constraints.values()),
    }
    dataset = lgb.Dataset(
        attempt_features(train, feature_names).to_numpy(),
        label=train["made"].to_numpy(),
        feature_name=feature_names,
        categorical_feature=["lift"],
    )
    booster = lgb.train(parameters, dataset, num_boost_round=boosting_rounds)
    validation_scores = booster.predict(
        attempt_features(validation, feature_names).to_numpy(),
        num_threads=PARAMETERS["num_threads"],
    )
    return MonotonicAttemptModel(
        booster, IsotonicCalibration.fit(validation_scores, validation["made"].to_numpy())
    )

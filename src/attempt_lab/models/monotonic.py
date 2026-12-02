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
DYNAMIC_LOAD_CONSTRAINTS = {
    "jump_kg": -1,
    "jump_pct": -1,
    "weight_over_opener": -1,
    "weight_over_typical_best": -1,
    "weight_over_career_pr": -1,
    "jump_over_prior_sd": -1,
}
ALL_MONOTONE_CONSTRAINTS = FEATURE_CONSTRAINTS | DYNAMIC_LOAD_CONSTRAINTS
SEX_VALUES = ("F", "M", "Mx")
CATEGORICAL_FEATURES = ("lift", "sex_code", "federation_code")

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


def build_federation_vocab(train: pl.DataFrame, *, min_attempts: int = 5_000) -> tuple[str, ...]:
    """Return sorted training federations meeting the minimum sample count."""
    counts = (
        train.filter(pl.col("Federation").is_not_null())
        .group_by("Federation")
        .agg(pl.len().alias("_n"))
        .filter(pl.col("_n") >= min_attempts)
        .sort("Federation")
    )
    return tuple(counts["Federation"].to_list())


def attempt_features(
    frame: pl.DataFrame,
    feature_names: Sequence[str] | None = None,
    federation_vocab: Sequence[str] = (),
) -> pl.DataFrame:
    """Compute every load-dependent and categorical feature from fixed context."""
    target_names = list(FEATURE_CONSTRAINTS if feature_names is None else feature_names)
    requested = set(target_names)
    weight = pl.col("weight_kg")
    mean = pl.col("strength_mean_kg")
    sd = pl.col("strength_sd_kg")
    valid = ((mean > 0) & mean.is_finite() & (sd > 0) & sd.is_finite()).fill_null(False)
    if not frame.select(valid.all()).item():
        raise ValueError("Every attempt needs a finite, positive strength prior mean and spread")

    derived: list[pl.Expr] = [
        (weight / mean).alias("weight_over_prior"),
        ((weight - mean) / sd).alias("load_z"),
    ]
    if "lift" in requested:
        derived.append(pl.col("lift").cast(pl.Enum(LIFTS)).to_physical())
    if requested.intersection(("jump_kg", "jump_pct", "jump_over_prior_sd")):
        prev = pl.col("prev_weight_kg")
        valid_prev = prev.is_finite() & (prev > 0)
        jump_kg = pl.when(valid_prev).then(weight - prev).otherwise(None).cast(pl.Float64)
        if "jump_kg" in requested:
            derived.append(jump_kg.alias("jump_kg"))
        if "jump_over_prior_sd" in requested:
            derived.append((jump_kg / sd).alias("jump_over_prior_sd"))
        if "jump_pct" in requested:
            derived.append(
                pl.when(valid_prev)
                .then((weight - prev) / prev)
                .otherwise(None)
                .cast(pl.Float64)
                .alias("jump_pct")
            )
    for prefix in ("prev", "opener"):
        prior_weight = pl.col(f"{prefix}_weight_kg")
        known = prior_weight.is_finite() & (prior_weight > 0)
        relative_name = f"{prefix}_weight_over_prior"
        z_name = f"{prefix}_load_z"
        if relative_name in requested:
            derived.append(pl.when(known).then(prior_weight / mean).alias(relative_name))
        if z_name in requested:
            derived.append(pl.when(known).then((prior_weight - mean) / sd).alias(z_name))
    if "weight_over_opener" in requested:
        opener = pl.col("opener_weight_kg")
        derived.append(
            pl.when(opener.is_finite() & (opener > 0))
            .then(weight / opener)
            .otherwise(None)
            .cast(pl.Float64)
            .alias("weight_over_opener")
        )
    if "weight_over_typical_best" in requested:
        typical = pl.col("history_typical_best_kg")
        derived.append(
            pl.when(typical.is_finite() & (typical > 0))
            .then(weight / typical)
            .otherwise(None)
            .cast(pl.Float64)
            .alias("weight_over_typical_best")
        )
    if "weight_over_career_pr" in requested:
        career_pr = pl.col("career_pr_kg")
        derived.append(
            pl.when(career_pr.is_finite() & (career_pr > 0))
            .then(weight / career_pr)
            .otherwise(None)
            .cast(pl.Float64)
            .alias("weight_over_career_pr")
        )
    if "sex_code" in requested:
        derived.append(
            pl.col("Sex").cast(pl.Enum(SEX_VALUES), strict=False).to_physical().alias("sex_code")
        )
    if "federation_code" in requested:
        fed_map = {fed: idx + 1 for idx, fed in enumerate(federation_vocab)}
        derived.append(
            pl.col("Federation")
            .replace_strict(fed_map, default=0, return_dtype=pl.Int32)
            .fill_null(0)
            .alias("federation_code")
        )
    return frame.with_columns(derived).select(*target_names)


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


def _apply_slot_calibration(
    frame: pl.DataFrame,
    raw: NDArray[np.float64],
    calibration: IsotonicCalibration,
    slot_calibration: dict[tuple[str, int], IsotonicCalibration],
) -> NDArray[np.float64]:
    probabilities = calibration.predict(raw)
    if slot_calibration:
        lifts = frame["lift"].to_numpy()
        slots = frame["attempt_num"].to_numpy()
        for (lift, slot), slot_map in slot_calibration.items():
            rows = (lifts == lift) & (slots == slot)
            if rows.any():
                probabilities[rows] = slot_map.predict(raw[rows])
    return probabilities


def _slot_calibration_to_list(
    slot_calibration: dict[tuple[str, int], IsotonicCalibration],
) -> list[dict]:
    return [
        {"lift": lift, "attempt_num": attempt_num, **calibration.to_dict()}
        for (lift, attempt_num), calibration in sorted(slot_calibration.items())
    ]


def _slot_calibration_from_list(entries: list[dict]) -> dict[tuple[str, int], IsotonicCalibration]:
    return {
        (group["lift"], group["attempt_num"]): IsotonicCalibration.from_dict(group)
        for group in entries
    }


@dataclass(frozen=True)
class MonotonicAttemptModel:
    booster: Booster
    calibration: IsotonicCalibration
    slot_calibration: dict[tuple[str, int], IsotonicCalibration] = field(default_factory=dict)
    federation_vocab: tuple[str, ...] = ()

    def predict_raw(self, frame: pl.DataFrame) -> NDArray[np.float64]:
        return self.booster.predict(
            attempt_features(frame, self.booster.feature_name(), self.federation_vocab).to_numpy(),
            num_threads=PARAMETERS["num_threads"],
        )

    def calibrate(self, frame: pl.DataFrame, raw: NDArray[np.float64]) -> NDArray[np.float64]:
        return _apply_slot_calibration(frame, raw, self.calibration, self.slot_calibration)

    def predict(self, frame: pl.DataFrame) -> NDArray[np.float64]:
        return self.calibrate(frame, self.predict_raw(frame))

    def with_slot_calibration(
        self, slot_calibration: dict[tuple[str, int], IsotonicCalibration]
    ) -> MonotonicAttemptModel:
        return MonotonicAttemptModel(
            self.booster, self.calibration, slot_calibration, self.federation_vocab
        )

    def to_dict(self) -> dict:
        saved: dict = {
            "format_version": MODEL_FORMAT_VERSION,
            "booster": self.booster.model_to_string(),
            **self.calibration.to_dict(),
        }
        if self.slot_calibration:
            saved["slot_calibration"] = _slot_calibration_to_list(self.slot_calibration)
        if self.federation_vocab:
            saved["federation_vocab"] = list(self.federation_vocab)
        return saved

    @classmethod
    def from_dict(cls, saved: dict) -> MonotonicAttemptModel:
        import lightgbm as lgb

        if saved["format_version"] != MODEL_FORMAT_VERSION:
            raise ValueError(f"Unsupported attempt model version {saved['format_version']}")
        return cls(
            lgb.Booster(model_str=saved["booster"]),
            IsotonicCalibration.from_dict(saved),
            _slot_calibration_from_list(saved.get("slot_calibration", [])),
            tuple(saved.get("federation_vocab", ())),
        )


def _train_single_booster(
    train: pl.DataFrame,
    feature_names: Sequence[str],
    *,
    federation_vocab: Sequence[str],
    boosting_rounds: int,
    num_leaves: int,
    learning_rate: float = PARAMETERS["learning_rate"],
    colsample_bytree: float = 1.0,
    reg_lambda: float = 0.0,
    early_stop_frame: pl.DataFrame | None = None,
    early_stopping_rounds: int | None = None,
    training_weight_column: str | None = None,
) -> Booster:
    import lightgbm as lgb

    constraints = [ALL_MONOTONE_CONSTRAINTS.get(name, 0) for name in feature_names]
    parameters = {
        **PARAMETERS,
        "learning_rate": learning_rate,
        "num_leaves": num_leaves,
        "feature_fraction": colsample_bytree,
        "lambda_l2": reg_lambda,
        "monotone_constraints": constraints,
    }
    categoricals = [name for name in CATEGORICAL_FEATURES if name in feature_names]
    rounds = boosting_rounds
    if early_stop_frame is not None and early_stopping_rounds is not None:
        sub_dataset = lgb.Dataset(
            attempt_features(train, feature_names, federation_vocab).to_numpy(),
            label=train["made"].to_numpy(),
            weight=train[training_weight_column].to_numpy() if training_weight_column else None,
            feature_name=list(feature_names),
            categorical_feature=categoricals,
        )
        es_dataset = lgb.Dataset(
            attempt_features(early_stop_frame, feature_names, federation_vocab).to_numpy(),
            label=early_stop_frame["made"].to_numpy(),
            feature_name=list(feature_names),
            categorical_feature=categoricals,
            reference=sub_dataset,
        )
        es_booster = lgb.train(
            parameters,
            sub_dataset,
            num_boost_round=boosting_rounds,
            valid_sets=[es_dataset],
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )
        rounds = int(es_booster.best_iteration or boosting_rounds)
        full_train = pl.concat([train, early_stop_frame])
    else:
        full_train = train

    dataset = lgb.Dataset(
        attempt_features(full_train, feature_names, federation_vocab).to_numpy(),
        label=full_train["made"].to_numpy(),
        weight=full_train[training_weight_column].to_numpy() if training_weight_column else None,
        feature_name=list(feature_names),
        categorical_feature=categoricals,
    )
    return lgb.train(parameters, dataset, num_boost_round=rounds)


def fit_attempt_model(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    *,
    context_features: tuple[str, ...] = (),
    extra_load_features: tuple[str, ...] = (),
    federation_vocab: tuple[str, ...] = (),
    boosting_rounds: int = BOOSTING_ROUNDS,
    num_leaves: int = PARAMETERS["num_leaves"],
    learning_rate: float = PARAMETERS["learning_rate"],
    colsample_bytree: float = 1.0,
    reg_lambda: float = 0.0,
    early_stop_frame: pl.DataFrame | None = None,
    early_stopping_rounds: int | None = None,
    fit_slot_cal: bool = False,
    training_weight_column: str | None = None,
) -> MonotonicAttemptModel:
    """Fit the constrained booster on training attempts and calibrate on validation."""
    if train["made"].n_unique() != 2 or validation["made"].n_unique() != 2:
        raise ValueError("Training and validation each require both made and missed attempts")
    feature_names = list(
        dict.fromkeys([*FEATURE_CONSTRAINTS, *extra_load_features, *context_features])
    )
    if training_weight_column is not None:
        if training_weight_column in feature_names:
            raise ValueError("Training weights must be distinct from model features")
        weights = train[training_weight_column]
        if not (weights.is_finite() & (weights > 0)).fill_null(False).all():
            raise ValueError("Training weights must be positive and finite")
        if early_stop_frame is not None and early_stopping_rounds is not None:
            stop_weights = early_stop_frame[training_weight_column]
            if not (stop_weights.is_finite() & (stop_weights > 0)).fill_null(False).all():
                raise ValueError("Training weights must be positive and finite")
    booster = _train_single_booster(
        train,
        feature_names,
        federation_vocab=federation_vocab,
        boosting_rounds=boosting_rounds,
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda,
        early_stop_frame=early_stop_frame,
        early_stopping_rounds=early_stopping_rounds,
        training_weight_column=training_weight_column,
    )
    validation_scores = booster.predict(
        attempt_features(validation, feature_names, federation_vocab).to_numpy(),
        num_threads=PARAMETERS["num_threads"],
    )
    pooled = IsotonicCalibration.fit(validation_scores, validation["made"].to_numpy())
    slot_cal: dict[tuple[str, int], IsotonicCalibration] = {}
    if fit_slot_cal:
        scored = validation.select("lift", "attempt_num", "made").with_columns(
            pl.Series("raw_probability", validation_scores)
        )
        slot_cal = fit_slot_calibrations(scored)
    return MonotonicAttemptModel(booster, pooled, slot_cal, federation_vocab)


def _prune_partition_features(
    feature_names: Sequence[str], partition_keys: tuple[str, ...], key: tuple
) -> list[str]:
    """Drop features that are constant or structurally absent inside a partition."""
    key_map = dict(zip(partition_keys, key, strict=True))
    excluded = set(partition_keys)
    slot = key_map.get("attempt_num")
    if slot == 1:
        excluded.update(
            {
                "prev_weight_kg",
                "prev_made",
                "jump_kg",
                "jump_pct",
                "opener_weight_kg",
                "opener_made",
                "weight_over_opener",
                "prior_makes_this_lift",
            }
        )
    elif slot == 2:
        excluded.update({"opener_weight_kg", "opener_made", "weight_over_opener"})

    lift = key_map.get("lift")
    if lift == "squat":
        excluded.update(
            {
                "squat_best_over_prior",
                "squat_makes_count",
                "bench_best_over_prior",
                "bench_makes_count",
            }
        )
    elif lift == "bench":
        excluded.update({"bench_best_over_prior", "bench_makes_count"})
    return [name for name in feature_names if name not in excluded]


def _partition_mask(frame: pl.DataFrame, partition_keys: tuple[str, ...], key: tuple) -> NDArray:
    mask = np.ones(frame.height, dtype=bool)
    for col, value in zip(partition_keys, key, strict=True):
        mask &= frame[col].to_numpy() == value
    return mask


@dataclass(frozen=True)
class PartitionedMonotonicModel:
    """Collection of slot- or lift-slot-specific monotonic boosters with shared calibration."""

    partition_keys: tuple[str, ...]
    boosters: dict[tuple, Booster]
    calibration: IsotonicCalibration
    slot_calibration: dict[tuple[str, int], IsotonicCalibration] = field(default_factory=dict)
    federation_vocab: tuple[str, ...] = ()

    def predict_raw(self, frame: pl.DataFrame) -> NDArray[np.float64]:
        predictions = np.empty(frame.height, dtype=np.float64)
        covered = np.zeros(frame.height, dtype=bool)
        for key, booster in self.boosters.items():
            mask = _partition_mask(frame, self.partition_keys, key)
            if not mask.any():
                continue
            subframe = frame.filter(pl.Series(mask))
            features = attempt_features(
                subframe, booster.feature_name(), self.federation_vocab
            ).to_numpy()
            predictions[mask] = booster.predict(features, num_threads=PARAMETERS["num_threads"])
            covered |= mask
        if not covered.all():
            raise ValueError("Missing partitioned booster for one or more rows in frame")
        return predictions

    def calibrate(self, frame: pl.DataFrame, raw: NDArray[np.float64]) -> NDArray[np.float64]:
        return _apply_slot_calibration(frame, raw, self.calibration, self.slot_calibration)

    def predict(self, frame: pl.DataFrame) -> NDArray[np.float64]:
        return self.calibrate(frame, self.predict_raw(frame))

    def with_slot_calibration(
        self, slot_calibration: dict[tuple[str, int], IsotonicCalibration]
    ) -> PartitionedMonotonicModel:
        return PartitionedMonotonicModel(
            self.partition_keys,
            self.boosters,
            self.calibration,
            slot_calibration,
            self.federation_vocab,
        )

    def to_dict(self) -> dict:
        saved: dict = {
            "model_type": "partitioned_monotonic",
            "format_version": MODEL_FORMAT_VERSION,
            "partition_keys": list(self.partition_keys),
            "partitions": [
                {"key": list(key), "booster": booster.model_to_string()}
                for key, booster in sorted(self.boosters.items())
            ],
            **self.calibration.to_dict(),
        }
        if self.slot_calibration:
            saved["slot_calibration"] = _slot_calibration_to_list(self.slot_calibration)
        if self.federation_vocab:
            saved["federation_vocab"] = list(self.federation_vocab)
        return saved

    @classmethod
    def from_dict(cls, saved: dict) -> PartitionedMonotonicModel:
        import lightgbm as lgb

        if saved.get("format_version") != MODEL_FORMAT_VERSION:
            raise ValueError(f"Unsupported attempt model version {saved.get('format_version')}")
        return cls(
            tuple(saved["partition_keys"]),
            {
                tuple(entry["key"]): lgb.Booster(model_str=entry["booster"])
                for entry in saved["partitions"]
            },
            IsotonicCalibration.from_dict(saved),
            _slot_calibration_from_list(saved.get("slot_calibration", [])),
            tuple(saved.get("federation_vocab", ())),
        )


def load_monotonic_model(saved: dict) -> MonotonicAttemptModel | PartitionedMonotonicModel:
    """Deserialize either a single-booster or partitioned monotonic model."""
    if saved.get("model_type") == "partitioned_monotonic":
        return PartitionedMonotonicModel.from_dict(saved)
    return MonotonicAttemptModel.from_dict(saved)


def fit_partitioned_attempt_model(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    *,
    partition_keys: tuple[str, ...],
    context_features: tuple[str, ...] = (),
    extra_load_features: tuple[str, ...] = (),
    federation_vocab: tuple[str, ...] = (),
    boosting_rounds: int = BOOSTING_ROUNDS,
    num_leaves: int = PARAMETERS["num_leaves"],
    fit_slot_cal: bool = True,
) -> PartitionedMonotonicModel:
    """Fit separate constrained boosters per partition and calibrate on validation."""
    if train["made"].n_unique() != 2 or validation["made"].n_unique() != 2:
        raise ValueError("Training and validation each require both made and missed attempts")
    base_features = list(
        dict.fromkeys([*FEATURE_CONSTRAINTS, *extra_load_features, *context_features])
    )
    boosters: dict[tuple, Booster] = {}
    for key_vals, part_train in train.sort(*partition_keys).group_by(
        *partition_keys, maintain_order=True
    ):
        key = key_vals if isinstance(key_vals, tuple) else (key_vals,)
        if part_train["made"].n_unique() != 2:
            raise ValueError(f"Partition {key} requires both made and missed training attempts")
        part_features = _prune_partition_features(base_features, partition_keys, key)
        boosters[key] = _train_single_booster(
            part_train,
            part_features,
            federation_vocab=federation_vocab,
            boosting_rounds=boosting_rounds,
            num_leaves=num_leaves,
        )

    placeholder_cal = IsotonicCalibration(
        np.array([0.0, 1.0]), np.array([PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR])
    )
    raw_model = PartitionedMonotonicModel(
        partition_keys, boosters, placeholder_cal, {}, federation_vocab
    )
    validation_scores = raw_model.predict_raw(validation)
    pooled = IsotonicCalibration.fit(validation_scores, validation["made"].to_numpy())
    slot_cal: dict[tuple[str, int], IsotonicCalibration] = {}
    if fit_slot_cal:
        scored = validation.select("lift", "attempt_num", "made").with_columns(
            pl.Series("raw_probability", validation_scores)
        )
        slot_cal = fit_slot_calibrations(scored)
    return PartitionedMonotonicModel(partition_keys, boosters, pooled, slot_cal, federation_vocab)

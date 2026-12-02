"""Estimate the historical jump band selected from a known attempt state."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from numpy.typing import NDArray

from attempt_lab.models.monotonic import CATEGORICAL_FEATURES, PARAMETERS, attempt_features
from attempt_lab.models.smooth_response import LOAD_FEATURES, NUM_GROUPS, _group_indices

if TYPE_CHECKING:
    from lightgbm import Booster

JUMP_BREAKS = (0.0, 0.025, 0.05, 0.10)
JUMP_LABELS = ("repeat", "0–2.5%", "2.5–5%", "5–10%", "over 10%")
CHOICE_TREES = 150
CHOICE_LEAVES = 31


def jump_classes(frame: pl.DataFrame) -> NDArray[np.int64]:
    weight = frame["weight_kg"].to_numpy()
    previous = frame["prev_weight_kg"].to_numpy()
    made = frame["prev_made"].to_numpy()
    if (
        not np.isfinite(weight).all()
        or not np.isfinite(previous).all()
        or (previous <= 0).any()
        or (weight < previous).any()
        or not np.isin(made, [0, 1]).all()
        or ((weight == previous) & (made == 1)).any()
    ):
        raise ValueError("Jump classes require a legal load and known previous attempt")
    return np.searchsorted(JUMP_BREAKS, (weight - previous) / previous, side="left")


def _legal_probabilities(
    frame: pl.DataFrame, concentrations: NDArray[np.float64]
) -> NDArray[np.float64]:
    probabilities = concentrations.copy()
    probabilities[frame["prev_made"].to_numpy() == 1, 0] = 0
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def choice_frequency_table(train: pl.DataFrame) -> NDArray[np.float64]:
    """Fit a smoothed lift, slot, and previous-result frequency control."""
    counts = np.ones((NUM_GROUPS, len(JUMP_LABELS)))
    np.add.at(counts, (_group_indices(train), jump_classes(train)), 1.0)
    return counts


def predict_choice_frequency(
    frame: pl.DataFrame, counts: NDArray[np.float64]
) -> NDArray[np.float64]:
    return _legal_probabilities(frame, counts[_group_indices(frame)])


@dataclass(frozen=True)
class WeightChoiceModel:
    booster: Booster
    federation_vocab: tuple[str, ...]

    def __post_init__(self) -> None:
        if LOAD_FEATURES.intersection(self.booster.feature_name()):
            raise ValueError("The choice distribution requires load-independent state features")

    def predict(self, frame: pl.DataFrame) -> NDArray[np.float64]:
        matrix = attempt_features(frame, self.booster.feature_name(), self.federation_vocab)
        probabilities = self.booster.predict(
            matrix.to_numpy(), num_threads=PARAMETERS["num_threads"]
        )
        return _legal_probabilities(frame, probabilities)

    def to_dict(self) -> dict:
        return {
            "model_type": "weight_choice",
            "format_version": 1,
            "booster": self.booster.model_to_string(),
            "federation_vocab": list(self.federation_vocab),
            "jump_breaks": list(JUMP_BREAKS),
        }

    @classmethod
    def from_dict(cls, saved: dict) -> WeightChoiceModel:
        import lightgbm as lgb

        if (
            saved["format_version"] != 1
            or saved["model_type"] != "weight_choice"
            or tuple(saved["jump_breaks"]) != JUMP_BREAKS
        ):
            raise ValueError("Unsupported weight choice model")
        return cls(lgb.Booster(model_str=saved["booster"]), tuple(saved["federation_vocab"]))


def fit_weight_choice(
    train: pl.DataFrame, *, state_features: Sequence[str], federation_vocab: tuple[str, ...]
) -> WeightChoiceModel:
    import lightgbm as lgb

    if LOAD_FEATURES.intersection(state_features):
        raise ValueError("The choice distribution requires load-independent state features")
    data = lgb.Dataset(
        attempt_features(train, state_features, federation_vocab).to_numpy(),
        label=jump_classes(train),
        feature_name=list(state_features),
        categorical_feature=[name for name in CATEGORICAL_FEATURES if name in state_features],
    )
    params = {name: value for name, value in PARAMETERS.items() if not name.startswith("monotone_")}
    model = lgb.train(
        {
            **params,
            "objective": "multiclass",
            "num_class": len(JUMP_LABELS),
            "num_leaves": CHOICE_LEAVES,
        },
        data,
        num_boost_round=CHOICE_TREES,
    )
    return WeightChoiceModel(model, federation_vocab)

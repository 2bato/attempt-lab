"""Measure historical support for proposed loads independently of make probability."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import polars as pl

from attempt_lab.models.weight_choice import jump_classes

OPENER_TAIL_FLOOR = 0.01
MIN_OPENER_STRATUM = 500


@dataclass(frozen=True)
class _OpenerGroup:
    strength_quartiles: np.ndarray
    sorted_ratios: tuple[np.ndarray, ...]


class JumpChoice(Protocol):
    def predict(self, frame: pl.DataFrame) -> np.ndarray: ...


def _opener_values(group: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    strength = group["strength_mean_kg"].to_numpy()
    if not np.all(np.isfinite(strength) & (strength > 0)):
        raise ValueError("Opener support requires a finite positive strength prior")
    return strength, group["weight_kg"].to_numpy() / strength


@dataclass(frozen=True)
class OpenerSupport:
    """Empirical upper tails by lift, sex, and prior-strength quartile."""

    groups: dict[tuple, _OpenerGroup]

    @classmethod
    def fit(cls, openers: pl.DataFrame) -> "OpenerSupport":
        groups = {}
        for key, frame in openers.partition_by("lift", "Sex", as_dict=True).items():
            if frame.height < MIN_OPENER_STRATUM:
                continue
            strength, ratios = _opener_values(frame)
            quartiles = np.quantile(strength, (0.25, 0.5, 0.75))
            strata = np.searchsorted(quartiles, strength, side="right")
            samples = []
            for band in range(4):
                matched = ratios[strata == band]
                samples.append(np.sort(matched if matched.size >= MIN_OPENER_STRATUM else ratios))
            groups[key] = _OpenerGroup(quartiles, tuple(samples))
        return cls(groups)

    def upper_tail(self, openers: pl.DataFrame) -> np.ndarray:
        result = np.full(openers.height, np.nan)
        for key, frame in (
            openers.with_row_index("_pos").partition_by("lift", "Sex", as_dict=True).items()
        ):
            group = self.groups.get(key)
            if group is None:
                continue
            strength, ratios = _opener_values(frame)
            strata = np.searchsorted(group.strength_quartiles, strength, side="right")
            indices = frame["_pos"].to_numpy()
            for band, sample in enumerate(group.sorted_ratios):
                mask = strata == band
                # Count choices at least this heavy; tied loads remain in the upper tail.
                result[indices[mask]] = (
                    1 - np.searchsorted(sample, ratios[mask], side="left") / sample.size
                )
        return result


def candidate_support(frame: pl.DataFrame, openers: OpenerSupport, jumps: JumpChoice) -> np.ndarray:
    """Return opener upper-tail frequency or later-attempt jump-band probability."""
    opener = (frame["attempt_num"] == 1).to_numpy()
    result = np.empty(frame.height, dtype=np.float64)
    if opener.any():
        result[opener] = openers.upper_tail(frame.filter(opener))
    if not opener.all():
        later = frame.filter(~opener)
        result[~opener] = jumps.predict(later)[np.arange(later.height), jump_classes(later)]
    return result

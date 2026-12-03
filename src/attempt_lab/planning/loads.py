"""Generate IPF-style standard loads and verified record attempts."""

import math
from dataclasses import dataclass
from enum import StrEnum

BAR_AND_COLLARS_KG = 25.0
STANDARD_STEP_KG = 2.5
RECORD_STEP_KG = 0.5


class RecordEligibility(StrEnum):
    UNKNOWN = "unknown"
    INELIGIBLE = "ineligible"
    ELIGIBLE = "eligible"


@dataclass(frozen=True)
class RecordRule:
    eligibility: RecordEligibility = RecordEligibility.UNKNOWN
    record_kg: float | None = None

    def __post_init__(self) -> None:
        if self.eligibility == RecordEligibility.ELIGIBLE and (
            self.record_kg is None or not math.isfinite(self.record_kg) or self.record_kg <= 0
        ):
            raise ValueError("A verified eligible record needs a finite positive weight")


def standard_loads(
    low: float, high: float, previous: float | None, made: bool
) -> tuple[float, ...]:
    """Retake a miss or go up by at least 2.5 kg after a make."""
    minimum = BAR_AND_COLLARS_KG if previous is None else previous + made * STANDARD_STEP_KG
    first = math.ceil(max(low, minimum, BAR_AND_COLLARS_KG) / STANDARD_STEP_KG)
    last = math.floor(high / STANDARD_STEP_KG)
    return tuple(units * STANDARD_STEP_KG for units in range(first, last + 1))


def record_loads(
    low: float, high: float, previous: float | None, made: bool, record_kg: float
) -> tuple[float, ...]:
    """The record must improve by at least 0.5 kg, with permission to chip."""
    minimum = max(low, BAR_AND_COLLARS_KG, record_kg + RECORD_STEP_KG)
    if previous is not None:
        minimum = max(minimum, previous + made * RECORD_STEP_KG)
    first = math.ceil(minimum / RECORD_STEP_KG)
    last = math.floor(high / RECORD_STEP_KG)
    return tuple(units * RECORD_STEP_KG for units in range(first, last + 1))

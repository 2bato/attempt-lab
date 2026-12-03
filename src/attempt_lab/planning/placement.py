"""Exact final-deadlift placement probabilities under fixed rival calls."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Standing:
    total_kg: float
    bodyweight_kg: float
    reached_order: int | None = None


@dataclass(frozen=True)
class FinalCall:
    weight_kg: float | None
    probability: float
    made: Standing
    missed: Standing

    def __post_init__(self) -> None:
        if not 0 <= self.probability <= 1:
            raise ValueError("A make probability must be in [0, 1]")

    def outcomes(self) -> tuple[tuple[Standing, float], ...]:
        return tuple(
            (standing, p)
            for standing, p in ((self.made, self.probability), (self.missed, 1 - self.probability))
            if p > 0
        )

    def expected_total(self) -> float:
        return sum(standing.total_kg * p for standing, p in self.outcomes())


def _ahead(rival: Standing, lifter: Standing) -> bool:
    if rival.total_kg != lifter.total_kg:
        return rival.total_kg > lifter.total_kg
    if rival.bodyweight_kg != lifter.bodyweight_kg:
        return rival.bodyweight_kg < lifter.bodyweight_kg
    first, second = rival.reached_order, lifter.reached_order
    if first is None or second is None or first == second:
        raise ValueError("Identical total and bodyweight need an order of reaching the total")
    return first < second


def placement_probability(call: FinalCall, rivals: Sequence[FinalCall], top: int) -> float:
    """Propagate the count of opponents ahead for each of the lifter's two outcomes."""
    if top < 1:
        raise ValueError("The requested placement must be positive")
    result = 0.0
    for standing, probability in call.outcomes():
        if standing.total_kg <= 0:
            continue
        # The overflow bucket (at least `top` ahead) can never be placed in the top k.
        count = [1.0] + [0.0] * (min(top, len(rivals) + 1) - 1)
        for rival in rivals:
            ahead = sum(p for rank, p in rival.outcomes() if _ahead(rank, standing))
            for i in range(len(count) - 1, 0, -1):
                count[i] = count[i] * (1 - ahead) + count[i - 1] * ahead
            count[0] *= 1 - ahead
        result += probability * sum(count)
    return result


def best_reply(options: Sequence[FinalCall], rivals: Sequence[FinalCall], top: int) -> FinalCall:
    """Choose a last attempt for placement, breaking ties by expected total."""
    return max(
        options, key=lambda call: (placement_probability(call, rivals, top), call.expected_total())
    )


def leader_follower(
    lead_options: Sequence[FinalCall],
    reply_options: Sequence[FinalCall],
    others: Sequence[FinalCall],
    *,
    lead_top: int,
    reply_top: int,
) -> tuple[FinalCall, FinalCall]:
    """Choose a call when one rival can observe it before making a best reply."""
    pairs = [(lead, best_reply(reply_options, (*others, lead), reply_top)) for lead in lead_options]
    return max(
        pairs,
        key=lambda pair: (
            placement_probability(pair[0], (*others, pair[1]), lead_top),
            pair[0].expected_total(),
        ),
    )

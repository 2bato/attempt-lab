"""Check independent opponent outcomes, IPF tiebreaks, and best responses."""

import pytest

from attempt_lab.planning.placement import (
    FinalCall,
    Standing,
    leader_follower,
    placement_probability,
)


def test_placement_mixes_both_lifter_outcomes_and_rival_makes() -> None:
    call = FinalCall(300, 0.6, Standing(755, 82.0), Standing(735, 82.0))
    rival_1 = FinalCall(310, 0.5, Standing(760, 82.5), Standing(745, 82.5))
    rival_2 = FinalCall(315, 0.2, Standing(755, 81.5), Standing(732, 81.5))

    assert placement_probability(call, (rival_1, rival_2), 1) == pytest.approx(0.6 * 0.5 * 0.8)
    assert placement_probability(call, (rival_1, rival_2), 2) == pytest.approx(
        0.6 * 0.9 + 0.4 * 0.8
    )


def test_equal_totals_compare_bodyweight_then_when_the_total_was_reached() -> None:
    call = FinalCall(295, 1.0, Standing(745, 82.03, 1), Standing(725, 82.03))
    heavier = FinalCall(307.5, 1.0, Standing(745, 82.41, 0), Standing(732.5, 82.41))
    assert placement_probability(call, (heavier,), 1) == 1.0
    same = FinalCall(307.5, 1.0, Standing(745, 82.03, 0), Standing(732.5, 82.03))
    assert placement_probability(call, (same,), 1) == 0.0
    unknown = FinalCall(307.5, 1.0, Standing(745, 82.03), Standing(732.5, 82.03))
    with pytest.raises(ValueError, match="order of reaching the total"):
        placement_probability(call, (unknown,), 1)


def test_one_rival_can_change_its_best_reply_after_the_leader_calls() -> None:
    lead_bank, reply_bank = Standing(700, 82.0), Standing(705, 82.5)
    lead = (
        FinalCall(270, 0.9, Standing(710, 82.0), lead_bank),
        FinalCall(285, 0.55, Standing(725, 82.0), lead_bank),
    )
    reply = (
        FinalCall(275, 0.8, Standing(720, 82.5), reply_bank),
        FinalCall(285, 0.2, Standing(730, 82.5), reply_bank),
    )

    assert leader_follower(lead, reply, (), lead_top=1, reply_top=1) == (lead[1], reply[1])

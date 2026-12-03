"""Check standard increases and the record-chip exception in the replay."""

from attempt_lab.analysis.meet_case_study import _candidate_weights, _record_weights


def test_standard_loads_handle_makes_misses_and_fractional_previous_loads() -> None:
    assert _candidate_weights(315, 295, 1)[0] == 297.5
    assert _candidate_weights(315, 295, 0)[0] == 295
    assert _candidate_weights(200, 197.5, 1)[0] == 200
    assert _candidate_weights(200, 198, 1)[0] == 202.5


def test_record_loads_include_only_half_kilo_chips_above_the_record() -> None:
    assert _record_weights(200, 197, 180, 1) == [198, 198.5, 199, 199.5]
    assert _record_weights(200, 198.5, 198.5, 1) == [199, 199.5]
    assert _record_weights(330, 350, 295, 1) == []

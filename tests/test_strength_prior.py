"""Regression tests for causality and attempt handling in strength priors."""

from datetime import date

import polars as pl
import pytest

from attempt_lab.config import LIFT_COLUMN_PREFIX
from attempt_lab.eval.strength import (
    apply_bodyweight_policy,
    select_bodyweight_policy,
    select_cold_start_policy,
    select_return_age_policy,
)
from attempt_lab.models import cold_start, return_age, strength
from attempt_lab.models.cold_start import add_cold_start_age_prior
from attempt_lab.models.return_age import RETURN_AGE_FACTOR, add_return_age_factors
from attempt_lab.models.strength import add_lift_history, add_strength_priors, lift_outcomes


def test_lift_history_excludes_same_day_and_future_results() -> None:
    outcomes = pl.DataFrame(
        {
            "meet_entry_id": [1, 2, 3, 4, 5, 6, 7],
            "Name": ["A", "A", "A", "A", "A", "A", "B"],
            "lift": ["squat", "squat", "squat", "squat", "squat", "bench", "squat"],
            "Date": [date(2024, 2, 1)] * 2 + [date(2024, 1, 1)] + [date(2025, 1, 1)] * 4,
            "best_kg": [200.0, 205.0, 190.0, 220.0, None, 110.0, 180.0],
            "BodyweightKg": [90.0, 82.0, 84.0, 88.0, 85.0, 88.0, 75.0],
        }
    )
    history = add_lift_history(outcomes).sort("meet_entry_id")
    assert history["last_best_kg"].to_list() == [190.0, 190.0, None, 205.0, 205.0, None, None]
    assert history["last_best_bodyweight_kg"].to_list() == [84, 84, None, 82, 82, None, None]
    assert history["gap_days"].to_list() == [31, 31, None, 335, 335, None, None]


def test_targets_keep_fractional_makes_and_distinguish_misses_from_missing() -> None:
    meets = pl.DataFrame(
        {
            "meet_entry_id": [1],
            "Name": ["A"],
            "Date": [date(2024, 1, 1)],
            "split": ["val"],
            "Sex": ["F"],
            "BodyweightKg": [80.5],
            **{
                f"{prefix}{number}Kg": [None]
                for prefix in LIFT_COLUMN_PREFIX.values()
                for number in (1, 2, 3)
            },
            "Squat1Kg": [200.0],
            "Squat2Kg": [201.0],
            "Squat3Kg": [-205.0],
            "Squat4Kg": [210.0],
            "Bench1Kg": [-100.0],
            "Deadlift1Kg": [0.0],
        }
    )
    observed = lift_outcomes(meets.lazy()).collect().select("lift", "best_kg", "took_attempt")
    assert observed.rows() == [
        ("squat", 201.0, True),
        ("bench", None, True),
        ("deadlift", None, False),
    ]


def test_priors_fit_population_spread_and_bodyweight_on_earlier_training_dates(monkeypatch) -> None:
    monkeypatch.setattr(strength, "MIN_OBSERVATIONS", 2)
    history = pl.DataFrame(
        {
            "meet_entry_id": list(range(10)),
            "Date": [
                date(2023, 1, 1),
                date(2023, 1, 1),
                date(2023, 2, 1),
                date(2023, 7, 1),
                date(2024, 1, 1),
                date(2024, 1, 1),
                date(2025, 1, 1),
                date(2025, 1, 1),
                date(2025, 1, 1),
                date(2025, 1, 1),
            ],
            "lift": ["squat"] * 10,
            "Sex": ["F"] * 7 + ["Mx"] + ["F"] * 2,
            "best_kg": [80.0, 100.0, 105.0, 135.0, 500.0, 100.0, 200.0, 90.0, None, None],
            "last_best_kg": [None, None, 100.0, 105.0, 100.0, 100.0, None, None, 100.0, 100.0],
            "gap_days": [None, None, 31, 150, 50, 400, None, None, 100, 100],
            # The two completed training pairs have lift ratios equal to bodyweight ratio squared.
            "BodyweightKg": [
                80.0,
                90.0,
                80 * 1.05**0.5,
                80 * (135 / 105) ** 0.5,
                90.0,
                110.0,
                100.0,
                85.0,
                None,
                130.0,
            ],
            "last_best_bodyweight_kg": [
                None,
                None,
                80.0,
                80.0,
                100.0,
                100.0,
                None,
                None,
                100.0,
                100.0,
            ],
        }
    )
    priors = add_strength_priors(history).sort("meet_entry_id")
    assert priors["prior_mean_kg"].to_list() == [100, 100, 100, 105, 100, 100, 90, 90, 100, 100]
    assert priors["fixed_sd_kg"][4] == pytest.approx((462.5) ** 0.5)
    assert priors["fixed_sd_kg"][4] == priors["fixed_sd_kg"][5]
    assert priors["gap_sd_kg"][4] < priors["gap_sd_kg"][5]
    assert priors["fixed_sd_kg"][6:8].to_list() == [10.0, 10.0]
    assert priors["bodyweight_exponent"][0:4].is_null().all()
    assert priors["bodyweight_exponent"][4:].to_list() == pytest.approx([2.0] * 6)
    assert priors["bodyweight_mean_kg"].to_list() == pytest.approx(
        [100, 100, 100, 105, 81, 121, 90, 90, 100, 100]
    )
    # This fixture has no lighter training observations.
    assert priors["directional_mean_kg"][4:].to_list() == pytest.approx(
        [100, 121, 90, 90, 100, 100]
    )


def test_directional_bodyweight_adjustments_use_separate_training_pairs(monkeypatch) -> None:
    monkeypatch.setattr(strength, "MIN_OBSERVATIONS", 2)
    ratios = [0.9, 0.95, 1.05, 1.1, 0.9, 1.1, 1.0, 1.3]
    outcomes = [100 * ratio ** (0.5 if ratio < 1 else 2) for ratio in ratios[:4]]
    history = pl.DataFrame(
        {
            "meet_entry_id": list(range(8)),
            "Date": [date(2023, 6, 1)] * 4 + [date(2024, 2, 1)] * 2 + [date(2025, 2, 1)] * 2,
            "lift": ["squat"] * 8,
            "Sex": ["F"] * 8,
            "best_kg": [*outcomes, 500.0, 10.0, None, None],
            "last_best_kg": [100.0] * 8,
            "gap_days": [100] * 8,
            "BodyweightKg": [ratio * 100 for ratio in ratios],
            "last_best_bodyweight_kg": [100.0] * 8,
        }
    )
    priors = add_strength_priors(history).sort("meet_entry_id")
    assert priors["directional_mean_kg"][:4].to_list() == [100.0] * 4
    assert priors["lighter_bodyweight_exponent"][4:].to_list() == pytest.approx([0.5] * 4)
    assert priors["heavier_bodyweight_exponent"][4:].to_list() == pytest.approx([2.0] * 4)
    assert priors["directional_mean_kg"][4:].to_list() == pytest.approx(
        [100 * 0.9**0.5, 121.0, 100.0, 100.0]
    )


def test_weigh_in_policy_uses_validation_winners_and_baseline_fallback() -> None:
    validation = {
        "by_weigh_in_direction": {
            "lighter": {
                "models": {"gap_aware": {"mae_kg": 2.0}, "directional_bodyweight": {"mae_kg": 2.0}}
            },
            "heavier": {
                "models": {"gap_aware": {"mae_kg": 3.0}, "directional_bodyweight": {"mae_kg": 2.0}}
            },
        }
    }
    policy = select_bodyweight_policy(validation)
    assert policy == {"lighter": "gap_aware", "heavier": "directional_bodyweight"}
    priors = pl.DataFrame(
        {
            "bodyweight_ratio": [0.9, 1.1, 1.0, 1.3, None],
            "prior_mean_kg": [100.0] * 5,
            "directional_mean_kg": [85.0, 120.0, 90.0, 130.0, 150.0],
        }
    )
    assert apply_bodyweight_policy(priors, policy)["selected_mean_kg"].to_list() == [
        100.0,
        120.0,
        100.0,
        100.0,
        100.0,
    ]


def test_cold_start_age_prior_is_causal_and_falls_back_without_support(monkeypatch) -> None:
    monkeypatch.setattr(cold_start, "MIN_WEIGHTED_AGE_SUPPORT", 0.5)
    priors = pl.DataFrame(
        {
            "meet_entry_id": list(range(8)),
            "lift": ["squat"] * 8,
            "Sex": ["F"] * 7 + ["M"],
            "Date": [date(2023, 2, 1)] * 2
            + [date(2023, 2, 2), date(2024, 2, 1)]
            + [date(2025, 2, 1)] * 4,
            "age_at_meet": [20.0, 40.0, 22.0, 22.0, 22.0, None, 22.0, 22.0],
            "best_kg": [100.0, 200.0, None, 500.0, 100.0, None, 150.0, 220.0],
            "last_best_kg": [None] * 6 + [150.0, None],
            "prior_mean_kg": [120.0] * 6 + [150.0, 200.0],
        }
    )
    estimates = add_cold_start_age_prior(priors)["cold_start_age_mean_kg"].to_list()
    assert estimates[:2] == [120.0, 120.0]
    assert estimates[2] == pytest.approx(100.166, abs=0.001)
    assert estimates[2:5] == pytest.approx([estimates[2]] * 3)
    assert estimates[5:] == [120.0, 150.0, 200.0]


def test_cold_start_policy_prefers_age_only_when_validation_error_falls() -> None:
    models = {"gap_aware": {"mae_kg": 10.0}, "cold_start_age": {"mae_kg": 10.0}}
    validation = {"by_history": {"no_prior_best": {"models": models}}}
    assert select_cold_start_policy(validation) == "gap_aware"
    models["cold_start_age"]["mae_kg"] = 9.0
    assert select_cold_start_policy(validation) == "cold_start_age"


def test_return_age_uses_earlier_stable_weigh_ins_and_falls_back(monkeypatch) -> None:
    monkeypatch.setattr(return_age, "MIN_WEIGHTED_AGE_SUPPORT", 0.5)
    monkeypatch.setattr(return_age, "RETURN_AGE_RIDGE", 0.0)
    priors = pl.DataFrame(
        {
            "meet_entry_id": list(range(9)),
            "lift": ["squat"] * 9,
            "Sex": ["F"] * 9,
            "Date": [date(2023, 2, 1)] * 3 + [date(2024, 2, 1)] * 2 + [date(2025, 2, 1)] * 4,
            "age_at_meet": [20.0, 60.0, 20.0, 20.0, 60.0, 20.0, None, 20.0, 20.0],
            "gap_days": [365] * 7 + [2000, None],
            "bodyweight_ratio": [1.0, 1.0, 1.2, 1.2, 1.0, 0.9, 1.0, 1.0, None],
            "last_best_kg": [100.0] * 8 + [None],
            "best_kg": [120.0, 90.0, 400.0, 500.0, 10.0, None, None, None, 60.0],
        }
    )
    assert add_return_age_factors(priors)[RETURN_AGE_FACTOR].to_list() == pytest.approx(
        [1.0, 1.0, 1.0, 1.2, 0.9, 1.2, 1.0, 1.0, 1.0]
    )


def test_return_age_policy_chooses_lower_validation_error() -> None:
    models = {"weigh_in_and_age": {"mae_kg": 10.0}, "weigh_in": {"mae_kg": 10.0}}
    scores = {"overall": {"models": models}}
    assert select_return_age_policy(scores) == "weigh_in"
    models["weigh_in_and_age"]["mae_kg"] = 9.9
    assert select_return_age_policy(scores) == "weigh_in_and_age"

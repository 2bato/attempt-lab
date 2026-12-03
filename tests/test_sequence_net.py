"""Exercise the causal mask, continuous load response, and optional context."""

from datetime import date

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

from attempt_lab.eval.sequence_net import entry_context  # noqa: E402
from attempt_lab.models.sequence_net import MonotonicSequenceNet  # noqa: E402


def test_gru_does_not_see_current_or_later_attempts() -> None:
    torch.manual_seed(12)
    net = MonotonicSequenceNet(context_size=2, federation_count=1, hidden=8)
    tokens = torch.randn(1, 9, 3)
    changed = tokens.clone()
    changed[:, 4:] += 10
    context = torch.zeros(1, 9, 2)
    loads = torch.zeros(1, 9)
    categories = torch.zeros(1, 9, 2, dtype=torch.long)
    before = net(tokens, context, loads, categories)
    after = net(changed, context, loads, categories)
    torch.testing.assert_close(before[:, :5], after[:, :5], atol=0, rtol=0)
    assert not torch.equal(before[:, 5:], after[:, 5:])


def test_load_curve_has_negative_derivative_between_grid_points() -> None:
    net = MonotonicSequenceNet(context_size=2, federation_count=1, hidden=8)
    loads = torch.linspace(-8, 8, 513, requires_grad=True)
    curve = torch.randn(1, 8)
    logits = net.logit(curve, loads)
    (derivative,) = torch.autograd.grad(logits.sum(), loads)
    assert torch.all(torch.diff(logits) < 0)
    assert torch.all(derivative < 0)


def test_field_strength_uses_other_lifters_and_earlier_bests() -> None:
    meets = pl.DataFrame(
        {
            "meet_entry_id": [1, 2, 3],
            "Federation": ["F"] * 3,
            "Date": [date(2025, 1, 2)] * 3,
            "MeetName": ["Meet"] * 3,
            "MeetCountry": ["USA"] * 3,
            "MeetState": ["NY"] * 3,
            "MeetTown": ["Albany"] * 3,
            "Sex": ["M"] * 3,
            "BodyweightKg": [90.0] * 3,
            "WeightClassKg": ["93", "90+", "93"],
            "TotalKg": [900.0, 850.0, 800.0],
        }
    )
    priors = pl.DataFrame(
        {
            "meet_entry_id": [1] * 3 + [2] * 3 + [3] * 3,
            "gap_days": [30] * 6 + [None] * 3,
            "prior_mean_kg": [100.0] * 3 + [200.0] * 3 + [1000.0] * 3,
        }
    )
    context = entry_context(meets.lazy(), priors.lazy()).collect().sort("meet_entry_id")
    assert context["weigh_in_over_class_cap"].to_list() == [90 / 93, None, 90 / 93]
    assert context["log_other_entrants"].to_list() == pytest.approx([np.log1p(2)] * 3)
    assert context["field_prior_strength"].to_list() == pytest.approx(
        [600 / 90 ** (2 / 3), 300 / 90 ** (2 / 3), 450 / 90 ** (2 / 3)]
    )

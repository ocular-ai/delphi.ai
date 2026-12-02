# Author: pstefanou12@
"""Tests for delphi.distributions.truncated.normal."""

import math

import pytest
import torch as ch

from delphi.base import errors
from delphi.distributions.truncated import normal
import delphi.oracle

# Natural parameter of a standard normal: [-1 / (2 variance), loc / variance].
_STANDARD = ch.tensor([-0.5, 0.0])


def _half_line():
    return delphi.oracle.Box(ch.tensor(0.0), ch.tensor(math.inf))


def test_rejection_draws_lie_in_the_set_and_estimate_the_mass():
    ch.manual_seed(0)
    truncated = normal.Normal(_STANDARD, lambda z: z > 1.0)
    assert truncated.mass is None
    samples = truncated.sample((2000,))
    assert bool((samples > 1.0).all())
    # P(z > 1) under a standard normal.
    assert truncated.mass == pytest.approx(0.1587, abs=0.02)


def test_a_box_is_sampled_exactly_by_inverse_cdf():
    ch.manual_seed(0)
    truncated = normal.Normal(_STANDARD, _half_line())
    samples = truncated.sample((50000,))
    assert bool((samples >= 0.0).all())
    assert truncated.mass == 0.5
    # The half-normal's mean is sqrt(2 / pi).
    assert float(samples.mean()) == pytest.approx(math.sqrt(2 / math.pi), abs=0.01)


def test_sample_shape_is_kept():
    ch.manual_seed(0)
    assert normal.Normal(_STANDARD, _half_line()).sample((4, 5)).shape == (4, 5)
    rejected = normal.Normal(_STANDARD, lambda z: z > 0.0).sample((4, 5))
    assert rejected.shape == (4, 5)


def test_hyperparameters_reach_the_rejection_sampler():
    truncated = normal.Normal(
        _STANDARD, lambda z: z > 3.0, hyperparameters={"min_acceptance": 1e-2}
    )
    with pytest.raises(errors.SamplingBudgetExceeded):
        truncated.sample((500,))


@pytest.mark.parametrize(
    "query",
    [
        lambda d: d.log_prob(ch.zeros(3)),
        lambda d: d.cdf(ch.zeros(3)),
        lambda d: d.icdf(ch.full((3,), 0.5)),
        lambda d: d.entropy(),
        lambda d: d.mean,
        lambda d: d.variance,
        lambda d: d.rsample((3,)),
    ],
    ids=["log_prob", "cdf", "icdf", "entropy", "mean", "variance", "rsample"],
)
def test_untruncated_quantities_raise(query):
    with pytest.raises(NotImplementedError):
        query(normal.Normal(_STANDARD, _half_line()))

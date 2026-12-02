# Author: pstefanou12@
"""Tests for delphi.distributions.truncated.normal."""

import math

import pytest
import torch as ch

from delphi.base import errors
from delphi.distributions.truncated import normal

# Natural parameter of a standard normal: [-1 / (2 variance), loc / variance].
_STANDARD = ch.tensor([-0.5, 0.0])


def _half_normal():
    return normal.Normal(
        _STANDARD, sampler="inverse_transform", hyperparameters={"lower": 0.0}
    )


def test_rejection_draws_lie_in_the_set_and_estimate_the_mass():
    ch.manual_seed(0)
    truncated = normal.Normal(_STANDARD, lambda z: z > 1.0)
    assert truncated.mass is None
    samples = truncated.sample((2000,))
    assert bool((samples > 1.0).all())
    # P(z > 1) under a standard normal.
    assert truncated.mass == pytest.approx(0.1587, abs=0.02)


def test_inverse_transform_samples_its_box_exactly():
    ch.manual_seed(0)
    truncated = _half_normal()
    assert truncated.mass == 0.5
    samples = truncated.sample((50000,))
    assert bool((samples >= 0.0).all())
    # The half-normal's mean is sqrt(2 / pi).
    assert float(samples.mean()) == pytest.approx(math.sqrt(2 / math.pi), abs=0.01)


def test_sample_shape_is_kept():
    ch.manual_seed(0)
    assert _half_normal().sample((4, 5)).shape == (4, 5)
    rejected = normal.Normal(_STANDARD, lambda z: z > 0.0).sample((4, 5))
    assert rejected.shape == (4, 5)


def test_log_prob_renormalizes_inside_the_set():
    value = ch.tensor([[-1.0], [0.5]])
    log_prob = _half_normal().log_prob(value)
    # The half-normal density is twice the normal's on [0, inf).
    expected = math.log(2.0) - 0.5 * 0.25 - 0.5 * math.log(2 * math.pi)
    assert float(log_prob[0]) == -math.inf
    assert float(log_prob[1]) == pytest.approx(expected, rel=1e-5)


def test_log_prob_estimates_an_unknown_mass_first():
    ch.manual_seed(0)
    truncated = normal.Normal(_STANDARD, lambda z: z > 0.0)
    truncated.log_prob(ch.tensor([[0.5]]))
    assert truncated.mass == pytest.approx(0.5, abs=0.02)


def test_hyperparameters_reach_the_rejection_sampler():
    truncated = normal.Normal(
        _STANDARD, lambda z: z > 3.0, hyperparameters={"min_acceptance": 1e-2}
    )
    with pytest.raises(errors.SamplingBudgetExceeded):
        truncated.sample((500,))


def test_rejection_needs_phi():
    with pytest.raises(ValueError, match="needs phi"):
        normal.Normal(_STANDARD)


def test_an_unsupported_sampler_raises():
    with pytest.raises(ValueError, match="supports the samplers"):
        normal.Normal(_STANDARD, lambda z: z > 0.0, sampler="mcmc")

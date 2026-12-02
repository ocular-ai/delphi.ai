# Author: pstefanou12@
"""Tests for delphi.sampling.inverse_transform."""

import math

import pydantic
import pytest
import torch as ch
import torch.distributions

from delphi.configs.sampling import inverse_transform as inverse_transform_configs
from delphi.sampling import inverse_transform


def test_draws_lie_in_the_box_with_its_mass():
    ch.manual_seed(0)
    dist = torch.distributions.Normal(ch.zeros(2), ch.ones(2))
    config = inverse_transform_configs.InverseTransformSamplingConfig(
        lower=ch.tensor([-1.0, 0.0]), upper=ch.tensor([1.0, math.inf])
    )
    samples, mass = inverse_transform.inverse_transform_sample(
        dist.cdf, dist.icdf, ch.Size([1000, 2]), config
    )
    assert bool((samples[:, 0].abs() <= 1.0).all())
    assert bool((samples[:, 1] >= 0.0).all())
    # P(|z| <= 1) P(z >= 0) under a standard normal.
    assert float(mass) == pytest.approx(0.6827 * 0.5, abs=1e-4)
    assert float(inverse_transform.box_mass(dist.cdf, config)) == float(mass)


def test_lower_above_upper_is_rejected():
    with pytest.raises(pydantic.ValidationError, match="exceed"):
        inverse_transform_configs.InverseTransformSamplingConfig(lower=1.0, upper=0.0)

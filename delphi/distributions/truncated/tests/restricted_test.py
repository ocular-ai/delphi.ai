# Author: pstefanou12@
"""Tests for delphi.distributions.truncated.restricted."""

import pytest
import torch as ch
import torch.distributions

from delphi.distributions.truncated import base, restricted
from delphi.exponential_family import (
    multivariate_normal_known_covariance,
    normal,
)


def _positive(z):
    return (z > 0).all(dim=-1)


def test_the_base_is_abstract():
    with pytest.raises(TypeError):
        base.Truncated(  # pylint: disable=abstract-class-instantiated
            torch.distributions.Normal(0.0, 1.0), _positive
        )


def test_multivariate_normal_draws_lie_in_the_set():
    ch.manual_seed(0)
    dist = torch.distributions.MultivariateNormal(ch.zeros(3), ch.eye(3))
    samples = restricted.Restricted(dist, _positive).sample((200,))
    assert samples.shape == (200, 3)
    assert bool(_positive(samples).all())


def test_sample_shape_is_kept():
    ch.manual_seed(0)
    dist = torch.distributions.MultivariateNormal(ch.zeros(2), ch.eye(2))
    samples = restricted.Restricted(dist, _positive).sample((4, 5))
    assert samples.shape == (4, 5, 2)


def test_exponential_family_multivariate_normal():
    ch.manual_seed(0)
    dist = multivariate_normal_known_covariance.MultivariateNormalKnownCovariance(
        ch.eye(2), ch.zeros(2), 2
    )
    truncated = restricted.Restricted(dist, _positive)
    assert truncated.event_shape == (2,)
    samples = truncated.sample((100,))
    assert samples.shape == (100, 2)
    assert bool(_positive(samples).all())


def test_exponential_family_normal():
    ch.manual_seed(0)
    dist = normal.Normal(ch.tensor([-0.5, 0.0]))
    samples = restricted.Restricted(dist, lambda z: z > 1.0).sample((100,))
    assert samples.shape == (100,)
    assert bool((samples > 1.0).all())


def test_sampling_records_the_mass():
    ch.manual_seed(0)
    dist = torch.distributions.Normal(0.0, 1.0)
    truncated = restricted.Restricted(dist, lambda z: z > 1.0)
    assert truncated.mass_ is None
    truncated.sample((500,))
    # P(z > 1) under a standard normal.
    assert truncated.mass_ == pytest.approx(0.1587, abs=0.03)


def test_validate_args_constructs_and_samples():
    dist = torch.distributions.Normal(0.0, 1.0)
    truncated = restricted.Restricted(dist, lambda z: z > 0.0, validate_args=True)
    assert bool((truncated.sample((10,)) > 0.0).all())

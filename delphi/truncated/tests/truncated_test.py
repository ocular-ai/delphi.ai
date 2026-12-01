# Author: pstefanou12@
"""Tests for delphi.truncated.truncated."""

import torch as ch
import torch.distributions

from delphi.exponential_family import (
    multivariate_normal_known_covariance,
    normal,
)
from delphi.sampling import rejection
from delphi.truncated import truncated


def _positive(z):
    return (z > 0).all(dim=-1)


def test_multivariate_normal_draws_lie_in_the_set():
    ch.manual_seed(0)
    base = torch.distributions.MultivariateNormal(ch.zeros(3), ch.eye(3))
    dist = truncated.Truncated(base, _positive)
    samples = dist.sample((200,))
    assert samples.shape == (200, 3)
    assert bool(_positive(samples).all())


def test_sample_shape_is_kept():
    ch.manual_seed(0)
    base = torch.distributions.MultivariateNormal(ch.zeros(2), ch.eye(2))
    samples = truncated.Truncated(base, _positive).sample((4, 5))
    assert samples.shape == (4, 5, 2)


def test_exponential_family_multivariate_normal():
    ch.manual_seed(0)
    base = multivariate_normal_known_covariance.MultivariateNormalKnownCovariance(
        ch.eye(2), ch.zeros(2), 2
    )
    dist = truncated.Truncated(base, _positive)
    assert dist.event_shape == (2,)
    samples = dist.sample((100,))
    assert samples.shape == (100, 2)
    assert bool(_positive(samples).all())


def test_exponential_family_normal():
    ch.manual_seed(0)
    base = normal.Normal(ch.tensor([-0.5, 0.0]))
    samples = truncated.Truncated(base, lambda z: z > 1.0).sample((100,))
    assert samples.shape == (100,)
    assert bool((samples > 1.0).all())


def test_rejection_sampler_records_mass():
    ch.manual_seed(0)
    sampler = rejection.RejectionSampler()
    base = torch.distributions.Normal(0.0, 1.0)
    truncated.Truncated(base, lambda z: z > 1.0, sampler).sample((500,))
    assert sampler.mass_ is not None
    assert abs(sampler.mass_ - 0.1587) < 0.03


def test_validate_args_constructs_and_samples():
    base = torch.distributions.Normal(0.0, 1.0)
    dist = truncated.Truncated(base, lambda z: z > 0.0, validate_args=True)
    assert bool((dist.sample((10,)) > 0.0).all())

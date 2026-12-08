# Author: pstefanou12@
"""Tests for the truncated distributions' losses."""

import pytest
import torch as ch

from delphi.distributions.truncated import losses
from delphi.probability.exponential_family import exponential


def _phi(z):
    return z[:, 0] > 0.5


def _gradient(multiplier: float) -> ch.Tensor:
    theta = exponential.Exponential.to_natural(ch.tensor([1.0]))
    theta.requires_grad_()
    ch.manual_seed(0)
    sample = exponential.Exponential(theta.detach(), 1).sample([100])
    data = ch.cat([sample, exponential.Exponential.calc_suff_stat(sample)], 1)
    # The same seed gives every call the same rejection draws.
    ch.manual_seed(1)
    loss = losses.TruncatedExponentialFamilyDistributionNLL.apply(
        theta,
        data,
        _phi,
        1,
        exponential.Exponential,
        exponential.Exponential.calc_suff_stat,
    )
    (multiplier * loss).backward()
    assert theta.grad is not None
    return theta.grad


@pytest.mark.parametrize("multiplier", [-2.0, 0.0, 3.0])
def test_backward_scales_by_the_upstream_gradient(multiplier):
    assert ch.allclose(_gradient(multiplier), multiplier * _gradient(1.0))

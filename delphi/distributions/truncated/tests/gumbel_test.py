# Author: pstefanou12@
"""Tests for delphi.distributions.truncated.gumbel."""

import pytest
import torch as ch
import torch.distributions

from delphi.distributions.truncated import gumbel

# Natural parameter -exp(loc / scale) at scale 1: locs 0 and log 2.
_THETA = ch.tensor([-1.0, -2.0])


def test_inverse_transform_samples_its_box_exactly():
    ch.manual_seed(0)
    lower, upper = ch.tensor([0.0, 0.0]), ch.tensor([1.0, 2.0])
    truncated = gumbel.Gumbel(
        1.0,
        _THETA,
        2,
        sampler="inverse_transform",
        hyperparameters={"lower": lower, "upper": upper},
    )
    samples = truncated.sample((1000,))
    assert samples.shape == (1000, 2)
    assert bool(((samples >= lower) & (samples <= upper)).all())
    untruncated = torch.distributions.Gumbel(ch.log(-_THETA), 1.0)
    mass = (untruncated.cdf(upper) - untruncated.cdf(lower)).prod()
    assert truncated.mass == pytest.approx(float(mass), rel=1e-5)


def test_an_open_box_has_mass_one():
    truncated = gumbel.Gumbel(1.0, _THETA, 2, sampler="inverse_transform")
    assert truncated.mass == 1.0
    assert truncated.sample((10,)).shape == (10, 2)


def test_any_set_is_sampled_by_rejection():
    ch.manual_seed(0)
    truncated = gumbel.Gumbel(1.0, _THETA, 2, lambda z: (z > 0.0).all(-1))
    samples = truncated.sample((500,))
    assert samples.shape == (500, 2)
    assert bool((samples > 0.0).all())
    assert truncated.mass is not None

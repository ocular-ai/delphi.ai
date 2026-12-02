# Author: pstefanou12@
"""Tests for delphi.distributions.truncated.gumbel."""

import pytest
import torch as ch
import torch.distributions

from delphi.distributions.truncated import gumbel
import delphi.oracle

# Natural parameter -exp(loc / scale) at scale 1: locs 0 and log 2.
_THETA = ch.tensor([-1.0, -2.0])


def test_a_box_is_sampled_exactly_by_inverse_cdf():
    ch.manual_seed(0)
    box = delphi.oracle.Box(ch.tensor([0.0, 0.0]), ch.tensor([1.0, 2.0]))
    truncated = gumbel.Gumbel(1.0, _THETA, 2, box)
    samples = truncated.sample((1000,))
    assert samples.shape == (1000, 2)
    assert bool(box(samples).all())
    untruncated = torch.distributions.Gumbel(ch.log(-_THETA), 1.0)
    mass = untruncated.cdf(box.upper) - untruncated.cdf(box.lower)
    assert truncated.mass == pytest.approx(float(mass.prod()), rel=1e-5)


def test_any_other_set_is_sampled_by_rejection():
    ch.manual_seed(0)
    truncated = gumbel.Gumbel(1.0, _THETA, 2, lambda z: (z > 0.0).all(-1))
    samples = truncated.sample((500,))
    assert samples.shape == (500, 2)
    assert bool((samples > 0.0).all())
    assert truncated.mass is not None

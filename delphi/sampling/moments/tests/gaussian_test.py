# Author: pstefanou12@
"""Tests for delphi.sampling.moments.gaussian."""

import pytest
import torch as ch

from delphi.sampling.moments import gaussian


def test_rejection_moments_match_a_half_line():
    ch.manual_seed(0)
    sampler = gaussian.GaussianRejectionSampler(num_samples=20_000)
    result = sampler.moments(
        ch.zeros(1, 1), ch.ones(1), lambda z: z > 0, second_moment=True
    )
    assert float(result.mass) == pytest.approx(0.5, abs=0.02)
    # E[z | z > 0] = sqrt(2 / pi) and E[z^2 | z > 0] = 1.
    assert float(result.mean) == pytest.approx(0.7979, abs=0.03)
    assert float(result.second_moment) == pytest.approx(1.0, abs=0.05)


def test_untruncated_moments_are_exact():
    result = gaussian.UntruncatedGaussianMoments().moments(
        ch.tensor([[2.0]]), ch.tensor(3.0), None, second_moment=True
    )
    assert float(result.mean) == 2.0
    assert float(result.second_moment) == 7.0

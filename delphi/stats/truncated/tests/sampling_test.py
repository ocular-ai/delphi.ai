# Author: pstefanou12@
"""Tests for the conditional moment samplers of the truncated regressions."""

import math

import torch as ch

from delphi.oracles import oracle
from delphi.stats.truncated import sampling


def test_outputs_truncated_alone_are_uncorrelated():
    """Sampled jointly, they still match the exact moments output by output."""
    intervals = oracle.Intervals((0.5, math.inf))
    loc = ch.tensor([[0.0, 1.0], [1.5, -0.5]], dtype=ch.float64)
    variance = ch.tensor([1.3, 0.7], dtype=ch.float64)
    exact = sampling.ClosedFormGaussianSampler().covariance(
        loc, variance, intervals, squares=True
    )
    ch.manual_seed(0)
    sampled = sampling.GaussianRejectionSampler(400_000).covariance(
        loc, variance, lambda z: intervals(z).all(-1, keepdim=True), squares=True
    )
    assert exact.shape == (2, 4, 4)
    assert (exact[:, 0, 1] == 0.0).all() and (exact[:, 0, 2] > 0.0).all()
    ch.testing.assert_close(sampled, exact, rtol=0.03, atol=0.03)


def test_closed_form_moments_match_sampled_ones():
    intervals = oracle.Intervals((-math.inf, -1.0), (0.5, 2.0))
    loc = ch.tensor([[0.0], [1.5], [-3.0]], dtype=ch.float64)
    variance = ch.tensor([1.3], dtype=ch.float64)
    exact = sampling.ClosedFormGaussianSampler().moments(
        loc, variance, intervals, fourth_moment=True
    )
    ch.manual_seed(0)
    sampled = sampling.GaussianRejectionSampler(20000, 20000).moments(
        loc, variance, intervals, fourth_moment=True
    )
    ch.testing.assert_close(exact.mass, sampled.mass.double(), rtol=0.02, atol=0.0)
    ch.testing.assert_close(exact.mean, sampled.mean, rtol=0.0, atol=0.03)
    for name in ("variance", "mean_square_covariance", "square_variance"):
        ch.testing.assert_close(
            getattr(exact, name)(), getattr(sampled, name)(), rtol=0.05, atol=0.05
        )

# Author: pstefanou12@
"""Tests for the conditional moment samplers of the truncated regressions."""

import math

import torch as ch

import delphi.oracle
from delphi.stats.truncated import sampling

_BOUNDS = ((-math.inf, -1.0), (0.5, 2.0))
_INTERVALS = delphi.oracle.Intervals(*_BOUNDS)


def _opaque(z: ch.Tensor) -> ch.Tensor:
    return _INTERVALS(z)


def _loc() -> ch.Tensor:
    return ch.tensor([[0.0], [1.5], [-3.0]], dtype=ch.float64)


def test_closed_form_is_exact_on_intervals_and_samples_a_plain_callable():
    sampler = sampling.ClosedFormGaussianSampler(
        sampling.GaussianRejectionSampler(20000, 20000)
    )
    variance = ch.tensor([1.3], dtype=ch.float64)
    exact = sampler.moments(_loc(), variance, _INTERVALS, fourth_moment=True)
    ch.manual_seed(0)
    sampled = sampler.moments(_loc(), variance, _opaque, fourth_moment=True)
    assert sampler.is_exact(_INTERVALS) and not sampler.is_exact(_opaque)
    assert exact.central is not None and sampled.central is None
    for name in ("variance", "mean_square_covariance", "square_variance"):
        ch.testing.assert_close(
            getattr(exact, name)(), getattr(sampled, name)(), rtol=0.05, atol=0.05
        )
    ch.testing.assert_close(exact.mass, sampled.mass.double(), rtol=0.02, atol=0.0)


def test_closed_form_raw_moments_match_its_central_ones():
    sampler = sampling.ClosedFormGaussianSampler(sampling.GaussianRejectionSampler())
    moments = sampler.moments(
        _loc(), ch.tensor([0.7]), _INTERVALS, second_moment=True, fourth_moment=True
    )
    second = moments.second_moment
    assert second is not None
    ch.testing.assert_close(second - moments.mean.pow(2), moments.variance())


def test_reused_moments_skip_a_repeated_point():
    calls = []

    class Counting(sampling.GaussianSampler):
        """Counts its calls and returns the untruncated moments."""

        def moments(
            self, loc, noise_var, phi, second_moment=False, fourth_moment=False
        ):
            calls.append(fourth_moment)
            return sampling.UntruncatedGaussianMoments().moments(
                loc, noise_var, phi, second_moment, fourth_moment
            )

    reused = sampling.ReusedGaussianSampler(Counting(), fourth_moment=True)
    variance = ch.tensor([1.0], dtype=ch.float64)
    first = reused.moments(_loc(), variance, _opaque)
    assert reused.moments(_loc(), variance, _opaque, fourth_moment=True) is first
    reused.moments(_loc() + 1.0, variance, _opaque)
    assert calls == [True, True]

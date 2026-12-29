# Author: pstefanou12@
"""Tests for a Gaussian's exact moments on a union of intervals."""

import math

import mpmath
import pytest
import torch as ch

from delphi.base import errors
from delphi.oracles import oracle
from delphi.stats.truncated import interval_moments

_UNION = oracle.Intervals((-math.inf, -3.0), (-1.5, -0.5), (1.0, math.inf))


def _sampled_moments(z: ch.Tensor) -> tuple[ch.Tensor, ch.Tensor, int]:
    """Return the mean and central moments 2 to 4 of draws, and their errors."""
    mean = z.mean()
    powers = ch.stack([(z - mean).pow(k) for k in (1, 2, 3, 4)])
    stats = powers.mean(1)
    standard_errors = powers.std(1) / math.sqrt(z.numel())
    return ch.cat([mean[None], stats[1:]]), standard_errors, z.numel()


def _closed_form(moments: interval_moments.GaussianMoments) -> ch.Tensor:
    return ch.cat([moments.mean.reshape(1), moments.central.flatten()])


@pytest.mark.parametrize("loc", [0.3, 2.0, -6.0])
def test_interval_moments_match_monte_carlo(loc):
    generator = ch.Generator().manual_seed(0)
    variance = 1.7
    draws = loc + math.sqrt(variance) * ch.randn(
        4_000_000, dtype=ch.float64, generator=generator
    )
    kept = draws[_UNION(draws)]
    moments = interval_moments.gaussian_moments(
        _UNION, ch.tensor([loc], dtype=ch.float64), ch.tensor(variance), 4
    )
    sampled, error, count = _sampled_moments(kept)
    assert float(moments.log_mass.exp()) == pytest.approx(
        count / draws.numel(), abs=5e-3
    )
    assert (_closed_form(moments) - sampled).abs().le(5.0 * error + 1e-12).all()


@pytest.mark.parametrize("threshold", [8.0, 30.0])
def test_interval_moments_hold_in_the_far_tail(threshold):
    # Inverse-CDF draws above the threshold, whose mass is far below 1e-15.
    uniform = ch.rand(
        2_000_000, dtype=ch.float64, generator=ch.Generator().manual_seed(1)
    )
    log_tail = ch.special.log_ndtr(ch.tensor(-threshold, dtype=ch.float64))  # pylint: disable=not-callable
    kept = -ch.special.ndtri((uniform.log() + log_tail).exp())  # pylint: disable=not-callable
    moments = interval_moments.gaussian_moments(
        oracle.Intervals((threshold, math.inf)),
        ch.zeros(1, dtype=ch.float64),
        ch.ones(1, dtype=ch.float64),
        4,
    )
    sampled, error, _ = _sampled_moments(kept)
    assert float(moments.log_mass) == pytest.approx(float(log_tail), rel=1e-12)
    assert (_closed_form(moments) - sampled).abs().le(5.0 * error).all()


def test_a_narrow_interval_far_out_keeps_its_tiny_variance():
    low, high = 8.0, 8.001
    moments = interval_moments.gaussian_moments(
        oracle.Intervals((low, high)),
        ch.zeros(1, dtype=ch.float64),
        ch.ones(1, dtype=ch.float64),
        4,
    )
    mpmath.mp.dps = 50

    def density(u):
        # The standard normal density over its value at low.
        return mpmath.exp(-((u - low) ** 2) / 2 - low * (u - low))

    mass = mpmath.quad(density, [low, high])
    mean = mpmath.quad(lambda u: u * density(u), [low, high]) / mass
    central = [
        mpmath.quad(lambda u, k=k: (u - mean) ** k * density(u), [low, high]) / mass
        for k in (2, 3, 4)
    ]
    expected = ch.tensor([float(mean), *map(float, central)], dtype=ch.float64)
    assert expected[1] < 1e-7
    ch.testing.assert_close(_closed_form(moments), expected, rtol=1e-7, atol=0.0)


def test_scaled_moments_are_the_set_s_rescaled():
    scaled = oracle.Scaled(_UNION, 2.0)
    loc = ch.tensor([0.4, -1.0], dtype=ch.float64)
    direct = interval_moments.gaussian_moments(
        _UNION, 2.0 * loc, ch.tensor(4.0 * 1.3), 4
    )
    rescaled = interval_moments.gaussian_moments(scaled, loc, ch.tensor(1.3), 4)
    ch.testing.assert_close(rescaled.mean, direct.mean / 2.0)
    powers = ch.tensor([4.0, 8.0, 16.0], dtype=ch.float64)[:, None]
    ch.testing.assert_close(rescaled.central, direct.central / powers)


def test_a_scaled_set_takes_a_scale_for_each_output():
    scales = ch.tensor([2.0, 0.5], dtype=ch.float64)
    loc = ch.tensor([[0.4, -1.0], [0.1, 0.3], [2.0, 1.0]], dtype=ch.float64)
    variance = ch.tensor([1.3, 0.7], dtype=ch.float64)
    joint = interval_moments.gaussian_moments(
        oracle.Scaled(_UNION, scales), loc, variance, 4
    )
    for output in range(2):
        alone = interval_moments.gaussian_moments(
            oracle.Scaled(_UNION, float(scales[output])),
            loc[:, output],
            variance[output],
            4,
        )
        ch.testing.assert_close(joint.mean[:, output], alone.mean)
        ch.testing.assert_close(joint.central[..., output], alone.central)


def test_only_intervals_and_their_rescalings_have_exact_moments():
    assert interval_moments.has_closed_form(_UNION)
    assert interval_moments.has_closed_form(oracle.Scaled(_UNION, 2.0))
    plain = oracle.Scaled(lambda z: z > 0.0, 2.0)
    assert not interval_moments.has_closed_form(plain)
    with pytest.raises(errors.InvalidArgumentTypeError, match="Intervals"):
        interval_moments.gaussian_moments(plain, ch.zeros(1), ch.ones(1), 2)

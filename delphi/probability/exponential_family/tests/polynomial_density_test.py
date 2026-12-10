# Author: pstefanou12@
"""Tests for the polynomial-log-density distribution on the unit box."""

import math

import pytest
import torch as ch

from delphi.base import errors
from delphi.probability.exponential_family import polynomial_density


def _series(degree: int, dims: int, scale: float, seed: int = 0):
    generator = ch.Generator().manual_seed(seed)
    terms = math.comb(degree + dims, dims) - 1
    theta = scale * ch.randn(terms, generator=generator, dtype=ch.float64)
    return polynomial_density.PolynomialLogDensity(degree).distribution(theta, dims)


def _monte_carlo(series, draws: int = 400000):
    """Return log Z and the mean, by importance sampling from the uniform."""
    ch.manual_seed(1)
    x = ch.rand(draws, series.dims, dtype=ch.float64)
    log_density = series.log_density.statistic(x) @ series.theta
    weights = ch.softmax(log_density, 0)
    return ch.logsumexp(log_density, 0) - math.log(draws), weights @ x


@pytest.mark.parametrize("degree,dims", [(8, 1), (4, 2)])
def test_log_normalizer_matches_monte_carlo(degree, dims):
    series = _series(degree, dims, 0.3)
    log_z, _ = _monte_carlo(series)
    assert float(series.log_normalizer) == pytest.approx(float(log_z), abs=5e-3)


@pytest.mark.parametrize("degree,dims", [(8, 1), (4, 2)])
def test_samples_have_the_density_mean(degree, dims):
    series = _series(degree, dims, 0.3)
    _, mean = _monte_carlo(series)
    ch.manual_seed(2)
    draws = series.sample((100000,))
    assert draws.shape == (100000, dims)
    ch.testing.assert_close(draws.mean(0), mean, atol=5e-3, rtol=0.0)


@pytest.mark.parametrize("degree,dims", [(8, 1), (4, 2)])
def test_cell_bounds_exceed_the_polynomial(degree, dims):
    series = _series(degree, dims, 1.0)
    bounds, cells = series._cell_bounds()  # pylint: disable=protected-access
    x = ch.rand(200000, dims, dtype=ch.float64, generator=ch.Generator().manual_seed(3))
    corner = (x * cells).floor().long().clamp(max=cells - 1)
    index = sum(corner[:, i] * cells ** (dims - 1 - i) for i in range(dims))
    values = series.log_density.statistic(x) @ series.theta
    assert bool((values <= bounds[index]).all())


def test_log_prob_integrates_to_one():
    series = _series(6, 1, 0.5)
    x = ch.linspace(0.0, 1.0, 20001, dtype=ch.float64)[:, None]
    density = series.log_prob(x).exp()
    assert float(ch.trapezoid(density, x[:, 0])) == pytest.approx(1.0, abs=1e-6)


def test_zero_theta_is_uniform():
    series = polynomial_density.PolynomialLogDensity(3).distribution(ch.zeros(9), 2)
    ch.testing.assert_close(series.log_prob(ch.rand(5, 2)), ch.zeros(5))


def test_log_prob_rejects_points_outside_the_box():
    series = polynomial_density.PolynomialLogDensity(2).distribution(ch.zeros(2), 1)
    with pytest.raises(ValueError):
        series.log_prob(ch.tensor([[1.5]]))


def test_theta_must_match_the_basis():
    with pytest.raises(ValueError, match="takes 5 coefficients"):
        polynomial_density.PolynomialLogDensity(2).distribution(ch.zeros(4), 2)


def test_sharply_peaked_density_exceeds_the_budget():
    series = polynomial_density.PolynomialLogDensity(2).distribution(
        ch.tensor([0.0, 1e4], dtype=ch.float64), 1
    )
    with pytest.raises(errors.SamplingBudgetExceeded):
        series.sample((10,))


def test_degree_must_be_positive():
    with pytest.raises(ValueError, match="at least 1"):
        polynomial_density.PolynomialLogDensity(0)


def test_adapting_to_a_box_keeps_the_density():
    # The basis on a sub-box spans the same polynomials, so fitting the same
    # function in either basis gives the same density.
    unit = polynomial_density.PolynomialLogDensity(4)
    boxed = unit.adapt(ch.tensor([[0.3], [0.6]], dtype=ch.float64))
    x = ch.linspace(0.0, 1.0, 101, dtype=ch.float64)[:, None]
    theta = ch.tensor([0.5, -0.2, 0.1, 0.05], dtype=ch.float64)
    target = unit.statistic(x) @ theta
    statistic = boxed.statistic(x)
    solved = ch.linalg.lstsq(  # pylint: disable=not-callable
        statistic - statistic.mean(0), target - target.mean()
    )
    ch.testing.assert_close(
        boxed.distribution(solved.solution, 1).log_prob(x),
        unit.distribution(theta, 1).log_prob(x),
    )


def test_cell_bounds_hold_for_a_basis_on_a_sub_box():
    series = (
        polynomial_density.PolynomialLogDensity(6)
        .adapt(ch.tensor([[0.3], [0.6]], dtype=ch.float64))
        .distribution(0.01 * ch.ones(6, dtype=ch.float64), 1)
    )
    bounds, cells = series._cell_bounds()  # pylint: disable=protected-access
    x = ch.rand(200000, 1, dtype=ch.float64, generator=ch.Generator().manual_seed(4))
    index = (x[:, 0] * cells).floor().long().clamp(max=cells - 1)
    values = series.log_density.statistic(x) @ series.theta
    assert bool((values <= bounds[index]).all())

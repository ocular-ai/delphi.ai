# Author: pstefanou12@
"""Tests for the truncated exponential series."""

import pytest
import torch as ch

from delphi.base import papers
from delphi.distributions.truncated import truncated_exponential_series
from delphi.probability.exponential_family import exponential_series

# Points of the trapezoid rule behind total variation on [0, 1].
_GRID = 20001


def _log_density(x: ch.Tensor) -> ch.Tensor:
    """Return the smooth, non-polynomial log-density sin(3x) + x^2."""
    return ch.sin(3.0 * x) + x**2


def _in_window(x: ch.Tensor) -> ch.Tensor:
    return (x[:, 0] > 0.3) & (x[:, 0] < 0.6)


def _sample(n: int, seed: int) -> ch.Tensor:
    """Draw n points of exp(f) on [0, 1] that fall in (0.3, 0.6)."""
    generator = ch.Generator().manual_seed(seed)
    accepted, total = [], 0
    while total < n:
        x = ch.rand(4 * n, 1, generator=generator, dtype=ch.float64)
        # max f < 2 on [0, 1], so exp(f - 2) is an acceptance probability.
        u = ch.rand(4 * n, generator=generator, dtype=ch.float64)
        x = x[u.log() < _log_density(x[:, 0]) - 2.0]
        x = x[_in_window(x)]
        accepted.append(x)
        total += x.size(0)
    return ch.cat(accepted)[:n].float()


def _total_variation(fitted: exponential_series.ExponentialSeries) -> float:
    """Return TV between the fit and exp(f) on the whole of [0, 1]."""
    x = ch.linspace(0.0, 1.0, _GRID, dtype=ch.float64)
    truth = _log_density(x).exp()
    truth = truth / ch.trapezoid(truth, x)
    density = fitted.log_prob(x[:, None].to(fitted.theta)).double().exp()
    return float(0.5 * ch.trapezoid((truth - density).abs(), x))


def _naive(samples: ch.Tensor, degree: int) -> exponential_series.ExponentialSeries:
    """Return the untruncated MLE on [0, 1], by Newton on the exact NLL."""
    dims = samples.size(1)
    statistic = exponential_series.ExponentialSeries.calc_suff_stat(
        degree, samples.double()
    ).mean(0)
    theta = ch.zeros(statistic.numel(), dtype=ch.float64)

    def nll(point):
        series = exponential_series.ExponentialSeries(degree, point, dims)
        return series.log_normalizer - statistic @ point

    for _ in range(50):
        gradient = ch.autograd.functional.jacobian(nll, theta)
        hessian = ch.autograd.functional.hessian(nll, theta)
        step = ch.linalg.solve(hessian, gradient)  # pylint: disable=not-callable
        theta = theta - step / (1.0 + float(gradient @ step) ** 0.5)
    return exponential_series.ExponentialSeries(degree, theta, dims)


# Degree 2, n = 10000, seeds 0-3: TV on [0, 1] measured 0.006 to 0.086; the
# exact conditional MLE on the same samples 0.018 to 0.072, the naive fit
# 0.587 to 0.590. Higher degrees extrapolate worse at this n, the exact MLE
# included, so only degree 2 is pinned.
@pytest.mark.long
def test_one_dimension_extrapolates_beyond_the_window():
    samples = _sample(10000, 100)
    model = truncated_exponential_series.TruncatedExponentialSeries(
        _in_window, 2, generator=ch.Generator().manual_seed(0)
    ).fit(samples)
    assert _total_variation(model.avg_) < 0.15
    assert _total_variation(_naive(samples, 2)) > 0.5


def test_degree_must_be_positive():
    with pytest.raises(ValueError, match="at least 1"):
        truncated_exponential_series.TruncatedExponentialSeries(_in_window, 0)


def test_samples_must_lie_in_the_box():
    samples = _sample(200, 0)
    samples[0, 0] = 1.5
    model = truncated_exponential_series.TruncatedExponentialSeries(
        lambda x: x[:, 0] < 2.0, 2
    )
    with pytest.raises(ValueError):
        model.fit(samples)


def test_newton_is_the_default():
    model = truncated_exponential_series.TruncatedExponentialSeries(_in_window, 2)
    assert model.hyperparameters.optimizer == "newton"


def test_cites_the_paper():
    assert papers.DKTZ21 in papers.cited_by(
        truncated_exponential_series.TruncatedExponentialSeries
    )

# Author: pstefanou12@
"""Tests for the truncated PDF."""

import numpy as np
import pytest
import torch as ch

from delphi.base import papers
from delphi.distributions.truncated import truncated_pdf
from delphi.probability.exponential_family import polynomial_density

_GRID = np.linspace(0.0, 1.0, 20001)
_WINDOW = (0.3, 0.6)


def _log_density(x: np.ndarray) -> np.ndarray:
    """Return the smooth, non-polynomial log-density sin(3x) + x^2."""
    return np.sin(3.0 * x) + x**2


def _in_window(x: ch.Tensor) -> ch.Tensor:
    return (x[:, 0] >= _WINDOW[0]) & (x[:, 0] <= _WINDOW[1])


def _sample(n: int, seed: int) -> ch.Tensor:
    """Draw n points of P(f, S) by inverting its CDF on a fine grid."""
    x = np.linspace(*_WINDOW, 200001)
    density = np.exp(_log_density(x))
    cdf = np.concatenate([[0.0], np.cumsum((density[1:] + density[:-1]) / 2)])
    u = np.random.default_rng(seed).random(n)
    return ch.tensor(np.interp(u, cdf / cdf[-1], x)[:, None])


def _total_variation(fitted: polynomial_density.PolynomialDensity) -> float:
    """Return TV between the fit and P(f, [0, 1]), on the whole interval."""
    truth = np.exp(_log_density(_GRID))
    truth /= np.trapezoid(truth, _GRID)
    grid = ch.tensor(_GRID[:, None])
    density = fitted.log_prob(grid).exp().numpy()
    return float(0.5 * np.trapezoid(np.abs(truth - density), _GRID))


def _naive(samples: ch.Tensor, degree: int) -> polynomial_density.PolynomialDensity:
    """Return the untruncated MLE on [0, 1], by Newton on the exact NLL."""
    model = polynomial_density.PolynomialLogDensity(degree).adapt(samples)
    target = model.statistic(samples).mean(0)
    theta = ch.zeros(target.numel(), dtype=ch.float64)

    def nll(point):
        return model.distribution(point, 1).log_normalizer - target @ point

    for _ in range(50):
        gradient = ch.autograd.functional.jacobian(nll, theta)
        hessian = ch.autograd.functional.hessian(nll, theta)
        step = ch.linalg.solve(hessian, gradient)  # pylint: disable=not-callable
        theta = theta - step / (1.0 + float(gradient @ step) ** 0.5)
    return model.distribution(theta, 1)


# Degree 2, n = 10000: TV on [0, 1] measured 0.007 and 0.025 over seeds 0-1;
# the exact sample MLE 0.009 to 0.086 over seeds 0-3, the naive fit 0.59.
def test_one_dimension_extrapolates_beyond_the_window():
    samples = _sample(10000, 0)
    model = truncated_pdf.TruncatedPDF(
        _in_window,
        polynomial_density.PolynomialLogDensity(2),
        generator=ch.Generator().manual_seed(0),
    ).fit(samples)
    assert _total_variation(model.avg_) < 0.15
    assert _total_variation(_naive(samples, 2)) > 0.5


def test_fits_in_float64():
    model = truncated_pdf.TruncatedPDF(
        _in_window,
        polynomial_density.PolynomialLogDensity(2),
        hyperparameters={"iterations": 1},
    ).fit(_sample(200, 0).float())
    assert model.theta.dtype == ch.float64


def test_samples_must_lie_in_the_box():
    samples = _sample(200, 0)
    samples[0, 0] = 1.5
    model = truncated_pdf.TruncatedPDF(
        lambda x: x[:, 0] < 2.0, polynomial_density.PolynomialLogDensity(2)
    )
    with pytest.raises(ValueError):
        model.fit(samples)


def test_cites_the_paper():
    assert papers.DKTZ21 in papers.cited_by(truncated_pdf.TruncatedPDF)

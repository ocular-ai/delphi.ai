# Author: pstefanou12@
"""Tests for the shifted Legendre polynomials."""

import numpy as np
import pytest
import torch as ch

from delphi.torchnomials import legendre


def _quadrature(nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Gauss nodes and weights for the uniform law on [0, 1]."""
    points, weights = np.polynomial.legendre.leggauss(nodes)
    return (points + 1.0) / 2.0, weights / 2.0


@pytest.mark.parametrize("norm", [False, True])
def test_univariate_matches_numpy(norm):
    x = np.linspace(0.0, 1.0, 41)
    degree = 15
    expected = np.stack(
        [
            np.polynomial.legendre.legval(2.0 * x - 1.0, np.eye(degree + 1)[j])
            for j in range(degree + 1)
        ],
        axis=-1,
    )
    if norm:
        expected = expected * np.sqrt(2.0 * np.arange(degree + 1) + 1.0)
    got = legendre.Legendre(degree, norm=norm).univariate(ch.tensor(x)[:, None])
    np.testing.assert_allclose(got[:, 0, :].numpy(), expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("degree,dims", [(60, 1), (10, 2)])
def test_gram_matrix_under_the_weight(norm, degree, dims):
    nodes, weights = _quadrature(70)
    grids = np.meshgrid(*([nodes] * dims), indexing="ij")
    points = ch.tensor(np.stack([g.ravel() for g in grids], axis=1))
    mass = np.ones(1)
    for _ in range(dims):
        mass = np.outer(mass, weights).ravel()
    family = legendre.Legendre(degree, dims, norm=norm)
    values = family.basis(points).numpy()
    gram = values.T @ (mass[:, None] * values)
    np.testing.assert_allclose(
        gram, np.diag(family.squared_norms().numpy()), atol=1e-12
    )


def test_fit_recovers_a_linear_density():
    # Density 2x on [0, 1]: E[P_1(2x - 1)] = E[2x - 1] = 1/3, so the
    # normalized coefficient is sqrt(3) / 3; higher ones vanish.
    ch.manual_seed(0)
    samples = ch.rand(400000, 1, dtype=ch.float64).sqrt()
    family = legendre.Legendre(3, norm=True).fit(samples)
    expected = np.array([1.0, np.sqrt(3.0) / 3.0, 0.0, 0.0])
    np.testing.assert_allclose(family.coefficients.numpy(), expected, atol=5e-3)


def test_normalizing_leaves_the_fitted_function():
    ch.manual_seed(1)
    samples = ch.rand(2000, 2, dtype=ch.float64) ** 2
    points = ch.rand(50, 2, dtype=ch.float64)
    raw = legendre.Legendre(6, 2, norm=False).fit(samples)
    normalized = legendre.Legendre(6, 2, norm=True).fit(samples)
    ch.testing.assert_close(raw(points), normalized(points))


def test_weight_is_the_uniform_on_the_box():
    weight = legendre.Legendre(3, 2).weight()
    ch.testing.assert_close(weight.mean, ch.full((2,), 0.5, dtype=ch.float64))
    assert weight.event_shape == (2,)

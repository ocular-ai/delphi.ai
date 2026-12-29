# Author: pstefanou12@
"""Tests for the sets that bound a linear model's residuals."""

import pytest
import torch as ch

from delphi.projection_sets import residual


def _ball(seed: int = 0):
    """Return a wide design, responses and E_r at radius 1 around them."""
    generator = ch.Generator().manual_seed(seed)
    X = ch.randn(30, 60, dtype=ch.float64, generator=generator)
    y = ch.randn(30, 1, dtype=ch.float64, generator=generator)
    anchor = ch.linalg.lstsq(X, y).solution  # pylint: disable=not-callable
    ball = residual.ResidualBall(X, y, 1.0, anchor)
    return X, y, ball


def test_projection_lands_on_the_boundary_at_the_nearest_point():
    X, y, ball = _ball()
    outside = 3.0 * ch.randn(60, 1, dtype=ch.float64)
    assert not ball.contains(outside)
    projected = ball.project(outside)
    residual = X @ projected - y
    ch.testing.assert_close(float(residual.norm()), 30**0.5, rtol=1e-6, atol=0.0)
    # Nearest: the step back is along the constraint's gradient X^T r.
    step = outside - projected
    gradient = X.T @ residual
    cosine = float((step.T @ gradient) / (step.norm() * gradient.norm()))
    assert cosine == pytest.approx(1.0, abs=1e-8)


def test_projection_keeps_points_inside():
    X, y, ball = _ball(seed=1)
    inside = ch.linalg.lstsq(X, y).solution  # pylint: disable=not-callable
    inside = inside + 1e-3 * ch.randn(60, 1, dtype=ch.float64)
    assert ball.contains(inside)
    assert ball.project(inside) is inside


def test_an_empty_set_cannot_be_projected_onto():
    generator = ch.Generator().manual_seed(2)
    X = ch.randn(200, 3, dtype=ch.float64, generator=generator)
    y = 5.0 * ch.randn(200, 1, dtype=ch.float64, generator=generator)
    ball = residual.ResidualBall(X, y, 1.0, ch.zeros(3, 1))
    with pytest.raises(ValueError, match="empty"):
        ball.project(ch.ones(3, 1, dtype=ch.float64))


def _spectral_set(dtype: ch.dtype, entries: int = 0) -> residual.ResidualSpectralSet:
    """Return ``{|w_1 - 1| <= 2, |w_2 - 1| <= 4}``.

    On a design of ones, output k's constraint is ``(1 - w_k)^2 / sigma_k^2 <= r``.
    """
    return residual.ResidualSpectralSet(
        ch.ones(9, 1),
        ch.ones(9, 2),
        noise_var=ch.tensor([1.0, 4.0]),
        radius=4.0,
        anchor=ch.ones(1, 2),
        dtype=dtype,
        max_quadratic_entries=entries,
    )


@pytest.mark.parametrize("entries", [2**24, 0], ids=["quadratic", "direct"])
def test_the_spectral_set_bounds_each_output(entries):
    spectral = _spectral_set(ch.float32, entries)
    assert spectral.contains(ch.tensor([[2.9, 4.9]]))
    assert not spectral.contains(ch.tensor([[3.1, 1.0]]))
    assert not spectral.contains(ch.tensor([[1.0, 5.1]]))


def test_the_spectral_set_computes_in_its_dtype_not_the_datas():
    """Float32 cannot tell 3 + 1e-9 from the boundary, 3."""
    spectral = _spectral_set(ch.float64)
    assert not spectral.contains(ch.tensor([[3.0 + 1e-9, 1.0]], dtype=ch.float64))

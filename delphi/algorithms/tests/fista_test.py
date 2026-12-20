# Author: pstefanou12@
"""FISTA on lasso problems with hand-checkable solutions."""

import math

import pytest
import torch as ch

from delphi.algorithms import fista

ROOT_TWO = math.sqrt(2.0)


def _solve(solver: fista.Fista, tolerance: float = 1e-10, limit: int = 500):
    solver.start()
    for _ in range(limit):
        if solver.converged(tolerance):
            break
        solver.step()
    return solver


def _problem():
    """Return X = sqrt(2) I and y with X^T X / n = I and X^T y / n = (2, 0.5)."""
    features = ROOT_TWO * ch.eye(2, dtype=ch.float64)
    targets = ROOT_TWO * ch.tensor([2.0, 0.5], dtype=ch.float64)
    return features, targets


@pytest.mark.parametrize(
    "point,threshold,expected",
    [
        ([3.0, -3.0, 0.5, -0.5, 0.0], 1.0, [2.0, -2.0, 0.0, 0.0, 0.0]),
        ([3.0, -3.0], 0.0, [3.0, -3.0]),
    ],
)
def test_soft_threshold_shrinks_toward_zero(point, threshold, expected):
    shrunk = fista.soft_threshold(ch.tensor(point), threshold)
    ch.testing.assert_close(shrunk, ch.tensor(expected))


def test_lipschitz_constant_is_the_top_eigenvalue_of_the_gram_over_n():
    features = ch.diag(ch.tensor([2.0, 1.0], dtype=ch.float64))
    # X^T X / n = diag(4, 1) / 2.
    assert fista.lipschitz_constant(features) == pytest.approx(2.0)


def test_two_dimensional_lasso_is_soft_thresholding_of_x_t_y_over_n():
    solver = _solve(fista.Fista(*_problem(), l1=1.0))
    ch.testing.assert_close(
        solver.coef, ch.tensor([1.0, 0.0], dtype=ch.float64), atol=1e-8, rtol=0.0
    )
    # The residual is sqrt(2) (1, 0.5): 2 (1 + 0.25) / (2 * 2), plus |1|.
    assert solver.objective == pytest.approx(0.625 + 1.0, abs=1e-8)
    assert solver.gap < 1e-9


def test_a_penalty_above_the_largest_correlation_gives_zero_with_no_gap():
    solver = _solve(fista.Fista(*_problem(), l1=2.5))
    assert bool((solver.coef == 0).all())
    assert solver.gap == pytest.approx(0.0, abs=1e-12)


def test_a_start_at_the_solution_is_already_certified():
    solver = fista.Fista(*_problem(), l1=1.0)
    solver.start(ch.tensor([1.0, 0.0], dtype=ch.float64))
    assert solver.converged(1e-12)


@pytest.mark.parametrize(
    "l1,targets",
    [(0.0, ch.ones(2)), (-1.0, ch.ones(2)), (1.0, ch.ones(3))],
    ids=["zero", "negative", "shape"],
)
def test_rejects_a_bad_penalty_or_shape(l1, targets):
    with pytest.raises(ValueError):
        fista.Fista(ch.eye(2), targets, l1)

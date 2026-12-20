# Author: pstefanou12@
"""The quantile interior point on problems with known optima."""

import pytest
import torch as ch

from delphi.algorithms import interior_point


def _levels(tau: float) -> ch.Tensor:
    return ch.full((3,), tau, dtype=ch.float64)


def _targets() -> ch.Tensor:
    return ch.tensor([1.0, 2.0, 10.0], dtype=ch.float64)


def _solve(X, y, tau, tolerance=1e-10, limit=100):
    solver = interior_point.QuantileInteriorPoint(X, y, tau)
    solver.start()
    for _ in range(limit):
        if solver.converged(tolerance):
            break
        solver.step()
    return solver


@pytest.mark.parametrize(
    "value,direction,expected",
    [
        ([1.0, 2.0], [1.0, 1.0], 1.0),
        ([1.0, 2.0], [-4.0, -1.0], interior_point.STEP_FRACTION * 0.25),
        ([1.0], [-0.5], 1.0),
    ],
    ids=["growing", "shrinking", "capped"],
)
def test_step_length_stops_short_of_the_boundary(value, direction, expected):
    length = interior_point.step_length(ch.tensor(value), ch.tensor(direction))
    assert length == pytest.approx(expected)


def test_the_median_is_the_least_absolute_deviation_fit():
    X = ch.ones(3, 1, dtype=ch.float64)
    solver = _solve(X, _targets(), _levels(0.5))
    assert float(solver.coef) == pytest.approx(2.0, abs=1e-7)
    # |1 - 2| + |2 - 2| + |10 - 2|.
    assert solver.objective == pytest.approx(9.0, abs=1e-6)
    assert solver.gap < 1e-9


def test_a_quantile_level_picks_that_order_statistic():
    X = ch.ones(3, 1, dtype=ch.float64)
    solver = _solve(X, _targets(), _levels(0.25))
    assert float(solver.coef) == pytest.approx(1.0, abs=1e-7)
    # 2 * (0.25 * (0 + 1 + 9)) at the residuals 0, 1, 9 above the fit.
    assert solver.objective == pytest.approx(5.0, abs=1e-6)


def test_exactly_fit_rows_leave_no_residual():
    X = ch.tensor([[1.0], [2.0], [3.0]], dtype=ch.float64)
    solver = _solve(X, 2.0 * X[:, 0], _levels(0.5))
    assert float(solver.coef) == pytest.approx(2.0, abs=1e-7)
    assert solver.objective == pytest.approx(0.0, abs=1e-6)


def test_the_start_is_feasible_but_not_certified_until_the_gap_closes():
    X = ch.ones(3, 1, dtype=ch.float64)
    solver = interior_point.QuantileInteriorPoint(X, _targets(), _levels(0.5))
    solver.start()
    # a = 1/2 and z - v = -r make both residuals vanish at tau = 1/2.
    assert solver.residuals() == pytest.approx((0.0, 0.0), abs=1e-12)
    assert solver.gap > 0.1
    assert not solver.converged(1e-10)


@pytest.mark.parametrize(
    "y,tau",
    [(ch.ones(2), ch.full((3,), 0.5)), (ch.ones(3), ch.full((3,), 1.5))],
    ids=["shape", "level"],
)
def test_rejects_bad_shapes_and_levels(y, tau):
    with pytest.raises(ValueError):
        interior_point.QuantileInteriorPoint(ch.ones(3, 1), y, tau)

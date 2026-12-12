# Author: pstefanou12@
"""Tests for the damped Newton optimizer."""

from collections.abc import Callable
import math

import pytest
import torch as ch

from delphi.optim import convergence, newton

# The quadratic 0.5 x^T A x - b^T x, minimized at A^-1 b.
_A = ch.tensor([[3.0, 1.0], [1.0, 2.0]], dtype=ch.float64)
_A_INVERSE = ch.tensor([[2.0, -1.0], [-1.0, 3.0]], dtype=ch.float64) / 5.0
_B = ch.tensor([1.0, -1.0], dtype=ch.float64)
_SOLUTION = _A_INVERSE @ _B


def _quadratic(
    start: ch.Tensor, **kwargs
) -> tuple[ch.nn.Parameter, newton.Newton, Callable[[], ch.Tensor]]:
    """Return a parameter, a Newton optimizer over it, and the closure."""
    x = ch.nn.Parameter(start.clone())
    kwargs.setdefault("tolerance", 1e-12)
    optimizer = newton.Newton([x], hessian=lambda point: _A.to(point.dtype), **kwargs)

    def closure() -> ch.Tensor:
        optimizer.zero_grad()
        loss = 0.5 * x @ _A.to(x.dtype) @ x - _B.to(x.dtype) @ x
        loss.backward()
        return loss

    return x, optimizer, closure


def _decrement(point: ch.Tensor) -> float:
    """Return the quadratic's Newton decrement at point."""
    grad = _A @ point - _B
    return float((grad @ _A_INVERSE @ grad).sqrt())


def test_full_step_solves_a_quadratic():
    x, optimizer, closure = _quadratic(
        ch.zeros(2, dtype=ch.float64), damping_threshold=math.inf
    )
    optimizer.step(closure)
    assert ch.allclose(x, _SOLUTION)


def test_damps_above_threshold():
    start = ch.tensor([5.0, -5.0], dtype=ch.float64)
    x, optimizer, closure = _quadratic(start)
    decrement = _decrement(start)
    optimizer.step(closure)
    assert decrement > 0.25
    expected = start - (start - _SOLUTION) / (1.0 + decrement)
    assert ch.allclose(x, expected)


def test_full_step_below_threshold():
    x, optimizer, closure = _quadratic(_SOLUTION + 1e-3)
    optimizer.step(closure)
    assert ch.allclose(x, _SOLUTION)


def test_steps_in_the_parameters_dtype():
    x, optimizer, closure = _quadratic(ch.zeros(2, dtype=ch.float32))
    optimizer.step(closure)
    assert x.dtype == ch.float32


def test_ridge_solves_a_singular_hessian():
    x = ch.nn.Parameter(ch.zeros(2, dtype=ch.float64))
    singular = ch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=ch.float64)
    optimizer = newton.Newton(
        [x],
        hessian=lambda point: singular,
        tolerance=0.0,
        ridge=1e-6,
        damping_threshold=math.inf,
    )

    def closure() -> ch.Tensor:
        optimizer.zero_grad()
        loss = (x[0] - 1.0) ** 2 / 2
        loss.backward()
        return loss

    optimizer.step(closure)
    assert ch.allclose(x, ch.tensor([1.0, 0.0], dtype=ch.float64), rtol=1e-5)


def test_step_requires_a_closure():
    _, optimizer, _ = _quadratic(ch.zeros(2, dtype=ch.float64))
    with pytest.raises(ValueError, match="closure"):
        optimizer.step()


def test_step_requires_every_gradient():
    used, unused = ch.nn.Parameter(ch.zeros(1)), ch.nn.Parameter(ch.zeros(1))
    optimizer = newton.Newton(
        [used, unused], hessian=lambda point: ch.eye(2), tolerance=0.0
    )

    def closure() -> ch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        loss = (used**2).sum()
        loss.backward()
        return loss

    with pytest.raises(ValueError, match="every parameter"):
        optimizer.step(closure)


def test_rejects_several_parameter_groups():
    first, second = ch.nn.Parameter(ch.zeros(1)), ch.nn.Parameter(ch.zeros(1))
    with pytest.raises(ValueError, match="one parameter group"):
        newton.Newton(
            [{"params": [first]}, {"params": [second]}],
            hessian=lambda point: ch.eye(2),
            tolerance=0.0,
        )


def test_reports_no_convergence_before_the_first_step():
    _, optimizer, _ = _quadratic(ch.zeros(2, dtype=ch.float64))
    assert optimizer.convergence is None


def test_convergence_reports_the_criterion_value_tolerance_and_steps():
    start = ch.tensor([2.0, 0.0], dtype=ch.float64)
    _, optimizer, closure = _quadratic(start, tolerance=1e-3)
    optimizer.step(closure)
    status = optimizer.convergence
    assert status is not None and not status.converged
    assert status.criterion is convergence.StopCriterion.DECREMENT
    assert status.value == pytest.approx(_decrement(start) ** 2)
    assert (status.tolerance, status.steps) == (1e-3, 1)
    assert str(status).startswith("Newton decrement^2 ")
    assert "> tolerance 1.0e-03 after 1 steps" in str(status)


def test_converges_once_the_decrement_reaches_the_tolerance():
    _, optimizer, closure = _quadratic(
        ch.tensor([2.0, 0.0], dtype=ch.float64), tolerance=1e-3
    )
    while not (optimizer.convergence and optimizer.convergence.converged):
        optimizer.step(closure)
    status = optimizer.convergence
    assert status.value <= 1e-3 and status.steps > 1
    assert "<= tolerance" in str(status)


def test_reads_a_callable_tolerance_after_every_step():
    tolerances = iter([0.0, 1.0])
    _, optimizer, closure = _quadratic(
        ch.tensor([2.0, 0.0], dtype=ch.float64), tolerance=lambda: next(tolerances)
    )
    optimizer.step(closure)
    assert optimizer.convergence is not None
    assert optimizer.convergence.tolerance == 0.0
    optimizer.step(closure)
    assert optimizer.convergence.tolerance == 1.0

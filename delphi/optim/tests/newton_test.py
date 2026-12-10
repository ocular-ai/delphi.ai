# Author: pstefanou12@
"""Tests for the damped Newton optimizer."""

from collections.abc import Callable
import math

import pytest
import torch as ch

from delphi.optim import newton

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
    optimizer = newton.Newton([x], hessian=lambda flat: _A, **kwargs)

    def closure() -> ch.Tensor:
        optimizer.zero_grad()
        loss = 0.5 * x @ _A @ x - _B @ x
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
    assert optimizer.decrement is not None and optimizer.decrement < 0.25
    assert ch.allclose(x, _SOLUTION)


def test_ridge_solves_a_singular_hessian():
    x = ch.nn.Parameter(ch.zeros(2, dtype=ch.float64))
    singular = ch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=ch.float64)
    optimizer = newton.Newton(
        [x], hessian=lambda flat: singular, ridge=1e-6, damping_threshold=math.inf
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


def test_rejects_several_parameter_groups():
    first, second = ch.nn.Parameter(ch.zeros(1)), ch.nn.Parameter(ch.zeros(1))
    with pytest.raises(ValueError, match="one parameter group"):
        newton.Newton(
            [{"params": [first]}, {"params": [second]}],
            hessian=lambda flat: ch.eye(2),
        )


def test_state_records_the_decrement():
    start = ch.tensor([2.0, 0.0], dtype=ch.float64)
    x, optimizer, closure = _quadratic(start)
    assert optimizer.decrement is None and optimizer.steps == 0
    optimizer.step(closure)
    state = optimizer.state[x]
    assert state["decrement"] == pytest.approx(_decrement(start))
    assert state["step"] == optimizer.steps == 1


def test_decrement_of_the_step_taken_is_the_decrement():
    start = ch.tensor([5.0, -5.0], dtype=ch.float64)
    x, optimizer, closure = _quadratic(start)
    optimizer.step(closure)
    taken = optimizer.decrement_of((start - x).detach())
    assert taken == pytest.approx(optimizer.decrement)


def test_decrement_of_a_shortened_step_shrinks():
    start = ch.tensor([5.0, -5.0], dtype=ch.float64)
    x, optimizer, closure = _quadratic(start)
    optimizer.step(closure)
    half = optimizer.decrement_of((start - x).detach() / 2)
    assert half == pytest.approx(optimizer.decrement / 2)


def test_decrement_of_needs_a_step():
    _, optimizer, _ = _quadratic(ch.zeros(2, dtype=ch.float64))
    with pytest.raises(RuntimeError, match="no step"):
        optimizer.decrement_of(ch.zeros(2))

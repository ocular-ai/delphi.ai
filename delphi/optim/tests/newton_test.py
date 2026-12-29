# Author: pstefanou12@
"""Tests for the damped Newton optimizer."""

from collections.abc import Callable
import math

import pytest
import torch as ch
from torch import nn

from delphi.base import errors
from delphi.optim import newton

# The quadratic 0.5 x^T A x - b^T x, minimized at A^-1 b.
_A = ch.tensor([[3.0, 1.0], [1.0, 2.0]], dtype=ch.float64)
_A_INVERSE = ch.tensor([[2.0, -1.0], [-1.0, 3.0]], dtype=ch.float64) / 5.0
_B = ch.tensor([1.0, -1.0], dtype=ch.float64)
_SOLUTION = _A_INVERSE @ _B


def _quadratic(
    start: ch.Tensor, **kwargs
) -> tuple[nn.Parameter, newton.Newton, Callable[[], ch.Tensor]]:
    """Return a parameter, a Newton optimizer over it, and the closure."""
    x = nn.Parameter(start.clone())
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
    x = nn.Parameter(ch.zeros(2, dtype=ch.float64))
    singular = ch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=ch.float64)
    optimizer = newton.Newton(
        [x],
        hessian=lambda point: singular,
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


def test_the_ridge_does_not_swamp_a_parameter_on_a_small_scale():
    """The first parameter's curvature is 1e-12 of the second's."""
    x = nn.Parameter(ch.zeros(2, dtype=ch.float64))
    curvature = ch.tensor([1.0, 1e12], dtype=ch.float64)
    optimizer = newton.Newton(
        [x], hessian=lambda _: ch.diag(curvature), damping_threshold=math.inf
    )

    def closure() -> ch.Tensor:
        optimizer.zero_grad()
        loss = 0.5 * (curvature * (x - 1.0).square()).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    assert ch.allclose(x, ch.ones(2, dtype=ch.float64), rtol=1e-6, atol=0.0)


def test_step_requires_a_closure():
    _, optimizer, _ = _quadratic(ch.zeros(2, dtype=ch.float64))
    with pytest.raises(errors.InvalidArgumentValueError, match="closure"):
        optimizer.step()


def test_step_requires_every_gradient():
    used, unused = nn.Parameter(ch.zeros(1)), nn.Parameter(ch.zeros(1))
    optimizer = newton.Newton([used, unused], hessian=lambda point: ch.eye(2))

    def closure() -> ch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        loss = (used**2).sum()
        loss.backward()
        return loss

    with pytest.raises(errors.InvalidArgumentValueError, match="every parameter"):
        optimizer.step(closure)


def test_rejects_several_parameter_groups():
    first, second = nn.Parameter(ch.zeros(1)), nn.Parameter(ch.zeros(1))
    with pytest.raises(errors.InvalidArgumentValueError, match="one parameter group"):
        newton.Newton(
            [{"params": [first]}, {"params": [second]}],
            hessian=lambda point: ch.eye(2),
        )


def test_diagnostics_describe_the_committed_solve():
    start = ch.zeros(2, dtype=ch.float64)
    _, optimizer, closure = _quadratic(start)
    assert optimizer.diagnostics is None
    optimizer.step(closure)
    record = optimizer.diagnostics
    assert record is not None and not record.repaired
    assert record.squared_decrement == pytest.approx(_decrement(start) ** 2)
    assert record.steps == 1
    optimizer.step(closure)
    assert optimizer.diagnostics.steps == 2


@pytest.mark.parametrize("damping_threshold", [0.25, math.inf])
@pytest.mark.parametrize("kept", [0.0, 0.5, 1.0])
def test_measures_the_part_of_the_step_kept(damping_threshold, kept):
    start = ch.tensor([5.0, -5.0], dtype=ch.float64)
    x, optimizer, closure = _quadratic(start, damping_threshold=damping_threshold)
    optimizer.step(closure)
    with ch.no_grad():
        x.copy_(start + kept * (x - start))
    optimizer.measure_kept_step()
    expected = (kept * _decrement(start)) ** 2
    assert optimizer.diagnostics.squared_decrement == pytest.approx(expected)
    assert optimizer.diagnostics.steps == 1


def test_a_halved_step_kept_whole_measures_the_same():
    # Curvature a tenth of the true one overshoots, so the step is halved.
    x = nn.Parameter(ch.ones(1, dtype=ch.float64))
    optimizer = newton.Newton(
        [x],
        hessian=lambda _: ch.full((1, 1), 0.1, dtype=ch.float64),
        damping_threshold=math.inf,
    )

    def closure() -> ch.Tensor:
        optimizer.zero_grad()
        loss = x.square().sum() / 2
        loss.backward()
        return loss

    optimizer.step(closure)
    assert x.item() > -2.0
    optimizer.measure_kept_step()
    assert optimizer.diagnostics.squared_decrement == pytest.approx(10.0)


def test_measuring_before_a_step_changes_nothing():
    _, optimizer, _ = _quadratic(ch.zeros(2, dtype=ch.float64))
    optimizer.measure_kept_step()
    assert optimizer.diagnostics is None


@pytest.mark.parametrize(
    "settings",
    [
        {"ridge": -1.0},
        {"ridge": math.inf},
        {"damping_threshold": math.nan},
        {"damping_threshold": -1.0},
    ],
)
def test_invalid_settings_use_delphi_errors(settings):
    with pytest.raises(errors.InvalidArgumentValueError):
        _quadratic(ch.zeros(2), **settings)


def test_negative_curvature_takes_a_descent_step_without_declaring_convergence():
    parameter = nn.Parameter(ch.ones(1))
    optimizer = newton.Newton([parameter], hessian=lambda _: -ch.eye(1))

    def closure():
        optimizer.zero_grad()
        loss = -parameter.square().sum() / 2
        loss.backward()
        return loss

    before = optimizer.step(closure)
    assert -parameter.square().sum() / 2 < before
    assert optimizer.diagnostics.repaired


def test_retry_does_not_change_the_next_hessian_or_ridge():
    point, optimizer, closure = _quadratic(ch.zeros(2))
    original = optimizer.hessian
    indefinite = ch.tensor([[1.0, 2.0], [2.0, 1.0]])
    optimizer.hessian = lambda _: indefinite
    optimizer.step(closure)
    ch.testing.assert_close(indefinite, ch.tensor([[1.0, 2.0], [2.0, 1.0]]))
    assert optimizer.diagnostics.repaired
    optimizer.hessian = original
    optimizer.step(closure)
    assert not optimizer.diagnostics.repaired
    assert optimizer.param_groups[0]["ridge"] == 1e-8
    assert ch.isfinite(point).all()


def test_default_ridge_is_effective_on_rank_one_float32_curvature():
    point = nn.Parameter(ch.zeros(2, dtype=ch.float32))
    optimizer = newton.Newton([point], hessian=lambda _: ch.ones(2, 2))

    def closure():
        optimizer.zero_grad()
        loss = (point.sum() - 1.0).square() / 2
        loss.backward()
        return loss

    before = optimizer.step(closure)
    assert (point.sum() - 1.0).square() / 2 < before
    assert optimizer.diagnostics.squared_decrement > 0


@pytest.mark.parametrize(
    ("hessian", "error"),
    [
        (ch.eye(3), errors.InvalidArgumentValueError),
        (ch.tensor([[1.0, 0.0], [2.0, 1.0]]), errors.EstimationError),
        (ch.eye(2) * math.nan, errors.EstimationError),
        (ch.ones(2, 2), errors.EstimationError),
        (-ch.eye(2), errors.EstimationError),
    ],
)
def test_rejected_hessian_keeps_parameters_and_step_count(hessian, error):
    point, optimizer, closure = _quadratic(ch.zeros(2), ridge=0.0)
    optimizer.hessian = lambda _: hessian
    with pytest.raises(error):
        optimizer.step(closure)
    assert optimizer.diagnostics is None
    ch.testing.assert_close(point, ch.zeros_like(point))


def test_nonfinite_gradient_does_not_update_either_block():
    first, second = nn.Parameter(ch.ones(1)), nn.Parameter(ch.zeros(1))
    optimizer = newton.Newton([first, second], hessian=lambda _: ch.eye(2))

    def closure():
        optimizer.zero_grad()
        loss = (first + second.sqrt()).sum()
        loss.backward()
        return loss

    with pytest.raises(errors.EstimationError, match="gradient"):
        optimizer.step(closure)
    assert first.item() == 1.0 and second.item() == 0.0
    assert optimizer.diagnostics is None


def test_exact_stationary_point_has_zero_decrement():
    point = nn.Parameter(ch.zeros(1))
    optimizer = newton.Newton([point], hessian=lambda _: ch.eye(1))

    def closure():
        optimizer.zero_grad()
        loss = point.square().sum() / 2
        loss.backward()
        return loss

    optimizer.step(closure)
    assert optimizer.diagnostics.squared_decrement == 0
    assert point.item() == 0


def test_named_parameters_take_a_joint_step_and_restore_the_diagnostics():
    model = nn.Linear(1, 1, dtype=ch.float64)
    with ch.no_grad():
        model.weight.zero_()
        model.bias.zero_()

    def hessian(flat):
        assert flat.shape == (2,)
        return _A

    optimizer = newton.Newton(
        model.named_parameters(),
        hessian,
        ridge=0.0,
        damping_threshold=math.inf,
    )

    def closure():
        optimizer.zero_grad()
        point = ch.cat([model.weight.flatten(), model.bias])
        loss = 0.5 * point @ _A @ point - _B @ point
        loss.backward()
        return loss

    optimizer.step(closure)
    ch.testing.assert_close(ch.cat([model.weight.flatten(), model.bias]), _SOLUTION)
    restored = newton.Newton(model.named_parameters(), hessian)
    restored.load_state_dict(optimizer.state_dict())
    assert restored.diagnostics == optimizer.diagnostics


def test_roundoff_of_a_long_float32_sum_is_symmetrized():
    point, optimizer, closure = _quadratic(
        ch.zeros(2), damping_threshold=math.inf, ridge=0.0
    )
    # A covariance summed over many rows is off by many times eps.
    roundoff = 100 * ch.finfo(ch.float32).eps
    optimizer.hessian = lambda _: ch.tensor([[1.0, roundoff], [-roundoff, 1.0]])
    optimizer.step(closure)
    ch.testing.assert_close(point, _B.float())


def test_an_asymmetric_hessian_is_an_error():
    _, optimizer, closure = _quadratic(ch.zeros(2))
    optimizer.hessian = lambda _: ch.tensor([[1.0, 0.01], [0.0, 1.0]])
    with pytest.raises(errors.EstimationError, match="symmetric"):
        optimizer.step(closure)


def test_backtracks_from_a_step_that_raises_the_loss():
    """On sqrt(1 + w^2) a full step maps w to -w^3, so from 2 it diverges.

    The step is -10. Halving it lands on -3, still above f(2), then on -0.5.
    """
    param = nn.Parameter(ch.tensor([2.0], dtype=ch.float64))

    def fit(**options):
        with ch.no_grad():
            param.fill_(2.0)
        optimizer = newton.Newton(
            [param],
            lambda w: ((1 + w.square()) ** -1.5).diag(),
            damping_threshold=math.inf,
            ridge=0.0,
            **options,
        )

        def closure():
            optimizer.zero_grad()
            loss = (1 + param.square()).sqrt().sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        return param.item()

    assert fit(max_backtracks=0) == pytest.approx(-8.0)
    assert fit(max_backtracks=1) == pytest.approx(2.0)
    assert fit() == pytest.approx(-0.5)
    # The recorded gradient stays the one the step was taken from.
    assert param.grad.item() == pytest.approx(2 / math.sqrt(5))


def test_a_trial_step_replays_the_losss_draws():
    """Otherwise sampling noise alone could reject a good step."""
    param = nn.Parameter(ch.tensor([1.0]))
    optimizer = newton.Newton([param], lambda w: ch.ones(1, 1))
    draws = []

    def closure():
        optimizer.zero_grad()
        draws.append(ch.randn(1).item())
        loss = param.square().sum() / 2 + 10 * draws[-1]
        loss.backward()
        return loss

    optimizer.step(closure)
    optimizer.step(closure)
    assert draws[0] == draws[1] and draws[2] == draws[3]
    assert draws[0] != draws[2]

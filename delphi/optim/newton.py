# Author: pstefanou12@
"""Damped Newton's method as a torch optimizer.

See https://en.wikipedia.org/wiki/Newton%27s_method_in_optimization.

Usage::

    optimizer = newton.Newton(
        model.parameters(), hessian=model.hessian
    )
    optimizer.step(closure)
    print(optimizer.diagnostics)
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
import math
from typing import Optional

import torch as ch
from torch import optim
from torch.nn import utils
from torch.optim.optimizer import ParamsT

from delphi.base import errors

# The most a step may raise the loss before backtracking: near the optimum a
# sampled loss can rise by about the squared decrement from its noise alone.
_MAX_LOSS_RISE = 1e-3


def _factor(hessian: ch.Tensor, ridge: float) -> tuple[ch.Tensor, bool]:
    """Return a Cholesky factor and whether curvature needed a second shift."""
    if not bool(ch.isfinite(hessian).all()):
        raise errors.EstimationError("Newton received a nonfinite Hessian.")
    # A long sum's rounding error varies by CPU, so allow far more than eps.
    tolerance = math.sqrt(ch.finfo(hessian.dtype).eps) * hessian.abs().max()
    if (hessian - hessian.T).abs().max() > tolerance:
        raise errors.EstimationError("Newton requires a symmetric Hessian.")
    matrix = 0.5 * hessian + 0.5 * hessian.T
    if ridge:
        # A smaller relative shift can round away entirely in float32.
        # Each entry's own scale, so no parameter's curvature is swamped.
        diagonal = matrix.diagonal().abs()
        scale = ch.where(diagonal > 0, diagonal, diagonal.mean())
        matrix.diagonal().add_(max(ridge, ch.finfo(matrix.dtype).eps) * scale)
    factor, info = ch.linalg.cholesky_ex(matrix)  # pylint: disable=not-callable
    # A singular matrix can still produce a last pivot of one ulp.
    tiny = ch.finfo(matrix.dtype).eps * matrix.diagonal().abs()
    repaired = bool(info) or bool((factor.diagonal().square() <= tiny).any())
    if repaired and not ridge:
        raise errors.EstimationError(
            "Newton requires positive curvature. Enable a positive ridge "
            "or increase the Hessian sample size."
        )
    if repaired:
        # The maximum absolute row sum bounds every eigenvalue in magnitude.
        # A single shift by twice this bound also handles negative curvature.
        bound = matrix.abs().sum(dim=1).max()
        matrix.diagonal().add_(2 * bound if bound > 0 else 1.0)
        factor, info = ch.linalg.cholesky_ex(matrix)  # pylint: disable=not-callable
    if bool(info) or not bool(ch.isfinite(factor).all()):
        raise errors.EstimationError(
            "Newton could not factor the Hessian. Check the curvature, "
            "enable a positive ridge or increase the Hessian sample size."
        )
    return factor, repaired


def _write(flat: ch.Tensor, params: list[ch.Tensor]) -> None:
    """Copy a flat vector into the parameters, in place."""
    sizes = [param.numel() for param in params]
    for param, value in zip(params, flat.split(sizes), strict=True):
        param.copy_(value.view_as(param))


@dataclass(frozen=True)
class _Step:
    """The last update, kept to measure it again.

    Attributes:
        start: The flat parameters before it.
        factor: The Cholesky factor of the matrix solved with.
        scale: The fraction of the full step taken.
    """

    start: ch.Tensor
    factor: ch.Tensor
    scale: float


@dataclass(frozen=True)
class NewtonDiagnostics:
    """Numerical measurements at the start of a completed Newton update.

    Attributes:
        squared_decrement: Inner product of the gradient and the solve, or
            that of the change kept, after ``measure_kept_step``.
        steps: Number of successful updates for this optimizer.
        repaired: Whether the solve needed a second diagonal shift.
    """

    squared_decrement: float
    steps: int
    repaired: bool


class Newton(optim.Optimizer):
    """Damped Newton with a single joint solve over all trainable parameters.

    A step with decrement above the damping threshold is scaled by
    1 / (1 + decrement). A step that raises the loss is then halved, since
    away from the optimum the quadratic model can overshoot to a flat region,
    where a small decrement would pass for convergence. The algorithm
    interprets the measured decrement.

    Attributes:
        hessian: Maps the current point to its square Hessian.
        metric_names: The measurements ``step_metrics`` exports.
    """

    metric_names = ("squared_decrement", "repaired")
    # A model need not precondition the gradient this rule solves for.
    solves_curvature = True

    def __init__(
        self,
        params: ParamsT,
        hessian: Callable[[ch.Tensor], ch.Tensor],
        *,
        damping_threshold: float = 0.25,
        ridge: float = 1e-8,
        max_backtracks: int = 20,
    ):
        """Initialize Newton.

        Args:
            params: Parameters, named parameters, or one parameter group.
            hessian: Takes one parameter in its own shape or several flattened
                and concatenated in group order.
            damping_threshold: Damp steps above this decrement. Infinity
                disables damping.
            ridge: Fraction of each diagonal entry added to it, or of the
                mean to a zero one, floored at machine epsilon when enabled.
                A failed factorization triggers one larger shift. Zero
                disables both shifts.
            max_backtracks: Halvings of a step that raises the loss; when
                they run out, the parameters stay put. Each trial calls the
                closure again on the same random draws. Zero accepts every
                step without a trial.

        Raises:
            errors.InvalidArgumentValueError: For invalid settings or more
                than one parameter group.
        """
        try:
            super().__init__(
                params,
                {
                    "damping_threshold": damping_threshold,
                    "ridge": ridge,
                    "max_backtracks": max_backtracks,
                },
            )
        except ValueError as e:
            raise errors.InvalidArgumentValueError(str(e)) from e
        except TypeError as e:
            raise errors.InvalidArgumentTypeError(str(e)) from e
        if len(self.param_groups) != 1:
            raise errors.InvalidArgumentValueError(
                "Newton solves one system over all parameters, so it takes one "
                f"parameter group; got {len(self.param_groups)}."
            )
        group = self.param_groups[0]
        if not group["params"]:
            raise errors.InvalidArgumentValueError("Newton needs parameters.")
        if not (
            group["damping_threshold"] >= 0
            and math.isfinite(group["ridge"])
            and group["ridge"] >= 0
            and group["max_backtracks"] >= 0
        ):
            raise errors.InvalidArgumentValueError(
                "damping_threshold, ridge and max_backtracks must be "
                "nonnegative and ridge finite."
            )
        if not callable(hessian):
            raise errors.InvalidArgumentTypeError("hessian must be callable.")
        self.hessian: Callable[[ch.Tensor], ch.Tensor] = hessian
        self._last: Optional[_Step] = None

    @ch.no_grad()
    def step(  # type: ignore[override]  # pylint: disable=arguments-renamed
        self, closure: Optional[Callable[[], ch.Tensor]] = None
    ) -> ch.Tensor:
        """Take one Newton step and record its numerical diagnostics.

        Args:
            closure: Zero gradients, backpropagate and return the scalar loss.

        Returns:
            The closure's loss at the parameters before the step.

        Raises:
            errors.InvalidArgumentValueError: For missing gradients, closure
                or incorrect Hessian shape.
            errors.EstimationError: If no finite descent step can be computed.
        """
        if closure is None:
            raise errors.InvalidArgumentValueError(
                "Newton needs a closure to compute the gradient."
            )
        if not callable(closure):
            raise errors.InvalidArgumentTypeError("closure must be callable.")
        draws = ch.random.get_rng_state()
        with ch.enable_grad():
            loss = closure()
        group = self.param_groups[0]
        params = group["params"]
        if any(param.grad is None for param in params):
            raise errors.InvalidArgumentValueError(
                "Newton needs a gradient for every parameter."
            )
        grad = ch.cat([param.grad.reshape(-1) for param in params])
        if not bool(ch.isfinite(grad).all()) or not bool(ch.isfinite(loss).all()):
            raise errors.EstimationError(
                "Newton received a nonfinite loss or gradient."
            )
        point = utils.parameters_to_vector(params).detach()
        direction, squared, repaired, factor = self._direction(
            point.view_as(params[0]) if len(params) == 1 else point, grad
        )
        decrement = math.sqrt(squared)
        damped = decrement > group["damping_threshold"]
        scale = 1.0 / (1.0 + decrement) if damped else 1.0
        direction.mul_(scale)
        candidate = point - direction
        if not bool(ch.isfinite(candidate).all()):
            raise errors.EstimationError(
                "Newton step would produce nonfinite parameters."
            )
        if group["max_backtracks"]:
            limit = float(loss) + min(squared, _MAX_LOSS_RISE)
            scale *= self._backtrack(closure, point, direction, limit, draws)
        else:
            _write(candidate, params)
        self._last = _Step(point, factor, scale)
        previous = self.diagnostics
        steps = 1 if previous is None else previous.steps + 1
        self.state[params[0]]["diagnostics"] = NewtonDiagnostics(
            squared, steps, repaired
        )
        return loss

    def _direction(
        self, point: ch.Tensor, grad: ch.Tensor
    ) -> tuple[ch.Tensor, float, bool, ch.Tensor]:
        """Return the full step, squared decrement, retry flag and factor."""
        group = self.param_groups[0]
        hess = self.hessian(point)
        if not isinstance(hess, ch.Tensor):
            raise errors.InvalidArgumentTypeError("hessian must return a tensor.")
        if hess.shape != (grad.numel(), grad.numel()):
            raise errors.InvalidArgumentValueError(
                f"Expected a {grad.numel()} by {grad.numel()} Hessian, got {hess.shape}."
            )
        factor, repaired = _factor(hess.to(grad), group["ridge"])
        direction = ch.cholesky_solve(grad[:, None], factor).squeeze(1)
        squared = float(grad @ direction)
        if not math.isfinite(squared) or (squared <= 0 and bool(grad.any())):
            raise errors.EstimationError("Newton found no finite descent direction.")
        return direction, squared, repaired, factor

    def _backtrack(
        self,
        closure: Callable[[], ch.Tensor],
        point: ch.Tensor,
        direction: ch.Tensor,
        limit: float,
        draws: ch.Tensor,
    ) -> float:
        """Halve the step until the loss is within limit, else undo it.

        Args:
            closure: As for ``step``, whose gradients are put back after.
            point: The parameters before the step.
            direction: The full step, already subtracted.
            limit: The largest acceptable loss.
            draws: The random state the first loss was drawn from.

        Returns:
            The fraction of ``direction`` taken; 0 when undone.
        """
        group = self.param_groups[0]
        params = group["params"]
        grads = [param.grad.clone() for param in params]
        accepted = False
        for halvings in range(group["max_backtracks"] + 1):
            step = direction / 2**halvings
            _write(point - step, params)
            ch.random.set_rng_state(draws)
            with ch.enable_grad():
                # False for a NaN, which a step out of the domain can give.
                accepted = float(closure().detach()) <= limit
            if accepted:
                break
        if not accepted:
            _write(point, params)
        for param, grad in zip(params, grads, strict=True):
            param.grad = grad
        return 0.5**halvings if accepted else 0.0

    @ch.no_grad()
    def measure_kept_step(self) -> None:
        """Measure the last step again, from where the parameters are now.

        For a caller that moves the parameters after the step, as a
        projection does. At a constrained optimum the full step never
        shrinks, though each one is undone, so its decrement never passes
        for convergence. This replaces ``squared_decrement`` with that of
        the change kept, ``c^T H c / scale^2`` for a step scaled by scale:
        the same value when the step was kept whole, and zero when it was
        undone. Without a step to measure, nothing changes.
        """
        last, diagnostics = self._last, self.diagnostics
        if last is None or diagnostics is None or not last.scale:
            return
        params = self.param_groups[0]["params"]
        change = last.start - utils.parameters_to_vector(params)
        # The norm of L^T c, for the solved matrix L L^T.
        kept = float((last.factor.T @ change).norm()) / last.scale
        self.state[params[0]]["diagnostics"] = replace(
            diagnostics, squared_decrement=kept**2
        )

    def step_metrics(self) -> dict[str, float]:
        """Return the last update's ``metric_names``, empty before the first."""
        status = self.diagnostics
        if status is None:
            return {}
        return {
            "squared_decrement": status.squared_decrement,
            "repaired": float(status.repaired),
        }

    @property
    def diagnostics(self) -> Optional[NewtonDiagnostics]:
        """Return the last successful solve, or None before the first update."""
        first = self.param_groups[0]["params"][0]
        return self.state.get(first, {}).get("diagnostics")

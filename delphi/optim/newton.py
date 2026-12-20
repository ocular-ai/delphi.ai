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
from dataclasses import dataclass
import math
from typing import Optional

import torch as ch
import torch.nn.utils
import torch.optim
from torch.optim.optimizer import ParamsT

from delphi.base import errors


def _factor(hessian: ch.Tensor, ridge: float) -> tuple[ch.Tensor, bool]:
    """Return a Cholesky factor and whether curvature needed a second shift."""
    if not bool(ch.isfinite(hessian).all()):
        raise errors.EstimationError("Newton received a nonfinite Hessian.")
    # Covariance reductions can round differently on either side of zero.
    tolerance = 8 * ch.finfo(hessian.dtype).eps * hessian.abs().max()
    if (hessian - hessian.T).abs().max() > tolerance:
        raise errors.EstimationError("Newton requires a symmetric Hessian.")
    matrix = 0.5 * hessian + 0.5 * hessian.T
    if ridge:
        # A smaller relative shift can round away entirely in float32.
        scale = matrix.diagonal().abs().mean()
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


@dataclass(frozen=True)
class NewtonDiagnostics:
    """Numerical measurements at the start of a completed Newton update.

    Attributes:
        squared_decrement: Inner product of the gradient and the solve.
        steps: Number of successful updates for this optimizer.
        repaired: Whether the solve needed a second diagonal shift.
    """

    squared_decrement: float
    steps: int
    repaired: bool


class Newton(torch.optim.Optimizer):
    """Damped Newton with a single joint solve over all trainable parameters.

    A step with decrement above the damping threshold is scaled by
    1 / (1 + decrement). The algorithm interprets the measured decrement.

    Attributes:
        hessian: Maps the current point to its square Hessian.
        metric_names: The measurements ``step_metrics`` exports.
    """

    metric_names = ("squared_decrement", "repaired")

    def __init__(
        self,
        params: ParamsT,
        hessian: Callable[[ch.Tensor], ch.Tensor],
        *,
        damping_threshold: float = 0.25,
        ridge: float = 1e-8,
    ):
        """Initialize Newton.

        Args:
            params: Parameters, named parameters, or one parameter group.
            hessian: Takes one parameter in its own shape or several flattened
                and concatenated in group order.
            damping_threshold: Damp steps above this decrement. Infinity
                disables damping.
            ridge: Fraction of the mean absolute diagonal added to each
                diagonal entry, floored at machine epsilon when enabled.
                A failed factorization triggers one larger shift. Zero
                disables both shifts.

        Raises:
            errors.InvalidArgumentValueError: For invalid settings or more
                than one parameter group.
        """
        try:
            super().__init__(
                params, {"damping_threshold": damping_threshold, "ridge": ridge}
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
        ):
            raise errors.InvalidArgumentValueError(
                "damping_threshold and ridge must be nonnegative and ridge finite."
            )
        if not callable(hessian):
            raise errors.InvalidArgumentTypeError("hessian must be callable.")
        self.hessian = hessian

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
        point = torch.nn.utils.parameters_to_vector(params).detach()
        direction, squared, repaired = self._direction(
            point.view_as(params[0]) if len(params) == 1 else point, grad
        )
        candidate = point - direction
        if not bool(ch.isfinite(candidate).all()):
            raise errors.EstimationError(
                "Newton step would produce nonfinite parameters."
            )
        offset = 0
        for param in params:
            size = param.numel()
            param.copy_(candidate[offset : offset + size].view_as(param))
            offset += size
        previous = self.diagnostics
        steps = 1 if previous is None else previous.steps + 1
        self.state[params[0]]["diagnostics"] = NewtonDiagnostics(
            squared, steps, repaired
        )
        return loss

    def _direction(
        self, point: ch.Tensor, grad: ch.Tensor
    ) -> tuple[ch.Tensor, float, bool]:
        """Return the damped direction, squared decrement and retry flag."""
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
        decrement = math.sqrt(squared)
        if decrement > group["damping_threshold"]:
            direction.div_(1.0 + decrement)
        return direction, squared, repaired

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

# Author: pstefanou12@
"""Damped Newton's method as a torch optimizer.

See https://en.wikipedia.org/wiki/Newton%27s_method_in_optimization.

Usage::

    optimizer = newton.Newton(
        model.parameters(), hessian=model.hessian, tolerance=1e-6
    )
    optimizer.step(closure)
    print(optimizer.convergence)
"""

from collections.abc import Callable, Iterable
from typing import Any, Optional, Union

import torch as ch
import torch.nn.utils
import torch.optim

from delphi.optim import convergence as convergence_lib


class Newton(torch.optim.Optimizer):
    """Damped Newton's method: steps by ``H^-1 g``.

    While the Newton decrement ``lambda = sqrt(g^T H^-1 g)`` exceeds
    ``damping_threshold`` the step is shrunk by ``1 / (1 + lambda)``,
    Nesterov's damped Newton, which converges from a start where full steps
    overshoot; below it the step is full. After each step it tests
    ``lambda^2`` against the tolerance and reports the outcome as
    ``convergence``.

    Attributes:
        hessian: Maps the parameters to their (k, k) Hessian: the single
            parameter in its own shape, or several flattened and
            concatenated in order.
        tolerance: The squared decrement at or below which Newton has
            converged, or a function returning it, read after every step.
    """

    def __init__(
        self,
        params: Union[Iterable[ch.Tensor], Iterable[dict[str, Any]]],
        hessian: Callable[[ch.Tensor], ch.Tensor],
        tolerance: Union[float, Callable[[], float]],
        damping_threshold: float = 0.25,
        ridge: float = 1e-8,
    ):
        """Initialize Newton.

        Args:
            params: The parameters, in a single group.
            hessian: Maps the parameters to their (k, k) Hessian; see the
                attribute.
            tolerance: The squared decrement at or below which Newton has
                converged, or a function returning it.
            damping_threshold: The decrement above which steps are damped;
                0 damps every step and ``inf`` none.
            ridge: Added to the Hessian's diagonal, as a fraction of its mean
                diagonal entry, so a singular Hessian still solves.

        Raises:
            ValueError: If a number is negative, or there is more than one
                parameter group.
        """
        if damping_threshold < 0.0 or ridge < 0.0:
            raise ValueError(
                "damping_threshold and ridge must be nonnegative; got "
                f"{damping_threshold} and {ridge}."
            )
        if not callable(tolerance) and tolerance < 0.0:
            raise ValueError(f"tolerance must be nonnegative; got {tolerance}.")
        super().__init__(
            params, {"damping_threshold": damping_threshold, "ridge": ridge}
        )
        if len(self.param_groups) != 1:
            raise ValueError(
                "Newton solves one system over all parameters, so it takes one "
                f"parameter group; got {len(self.param_groups)}."
            )
        self.hessian = hessian
        self.tolerance = tolerance

    @ch.no_grad()
    def step(  # type: ignore[override]  # pylint: disable=arguments-renamed
        self, closure: Optional[Callable[[], ch.Tensor]] = None
    ) -> ch.Tensor:
        """Take one Newton step and test convergence.

        Args:
            closure: Zeroes the gradients, recomputes the loss, backpropagates
                and returns the loss.

        Returns:
            The closure's loss, at the parameters before the step.

        Raises:
            ValueError: If closure is None, or leaves a parameter without a
                gradient.
        """
        if closure is None:
            raise ValueError("Newton needs a closure to compute the gradient.")
        # The closure backpropagates, which step's no_grad would block.
        with ch.enable_grad():
            loss = closure()
        (group,) = self.param_groups
        params = group["params"]
        if any(param.grad is None for param in params):
            raise ValueError("Newton needs a gradient for every parameter.")
        grad = ch.cat([param.grad.reshape(-1) for param in params])
        point = (
            params[0].detach()
            if len(params) == 1
            else torch.nn.utils.parameters_to_vector(params).detach()
        )
        hess = self.hessian(point).to(grad.dtype)
        hess = hess + group["ridge"] * hess.diagonal().mean() * ch.eye(
            hess.size(0), dtype=hess.dtype, device=hess.device
        )
        direction = ch.linalg.solve(hess, grad)  # pylint: disable=not-callable
        decrement_squared = float((grad @ direction).clamp_min(0.0))
        scale = 1.0
        if decrement_squared**0.5 > group["damping_threshold"]:
            scale /= 1.0 + decrement_squared**0.5
        offset = 0
        for param in params:
            size = param.numel()
            param.sub_(scale * direction[offset : offset + size].view_as(param))
            offset += size
        self._record(decrement_squared)
        return loss

    def _record(self, decrement_squared: float) -> None:
        """Count the step and store the outcome of the stopping test."""
        state = self._state
        state["step"] = state.get("step", 0) + 1
        tolerance = float(
            self.tolerance() if callable(self.tolerance) else self.tolerance
        )
        state["convergence"] = convergence_lib.Convergence(
            converged=decrement_squared <= tolerance,
            criterion=convergence_lib.StopCriterion.DECREMENT,
            value=decrement_squared,
            tolerance=tolerance,
            steps=state["step"],
        )

    @property
    def _state(self) -> dict:
        """The state of the group's first parameter, which holds the record."""
        return self.state[self.param_groups[0]["params"][0]]

    @property
    def convergence(self) -> Optional[convergence_lib.Convergence]:
        """The last step's stopping test, or None before the first step."""
        return self._state.get("convergence")

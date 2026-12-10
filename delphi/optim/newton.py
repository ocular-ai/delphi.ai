# Author: pstefanou12@
"""Damped Newton's method as a torch optimizer.

Usage::

    optimizer = newton.Newton(model.parameters(), hessian=model.hessian)
    optimizer.step(closure)
"""

from collections.abc import Callable, Iterable
from typing import Any, Optional, Union

import torch as ch
import torch.nn.utils
import torch.optim


class Newton(torch.optim.Optimizer):
    """Damped Newton's method: steps by ``H^-1 g``.

    While the Newton decrement ``lambda = sqrt(g^T H^-1 g)`` exceeds
    ``damping_threshold`` the step is shrunk by ``1 / (1 + lambda)``,
    Nesterov's damped Newton, which converges from a start where full steps
    overshoot; below it the step is full, scaled by ``lr``. Each step records
    ``decrement``, ``step``, and the ``hessian`` and ``scale`` it stepped by in
    the state of the group's first parameter.

    Attributes:
        hessian: Maps the flattened parameters to their (k, k) Hessian.
    """

    def __init__(
        self,
        params: Union[Iterable[ch.Tensor], Iterable[dict[str, Any]]],
        hessian: Callable[[ch.Tensor], ch.Tensor],
        lr: float = 1.0,
        damping_threshold: float = 0.25,
        ridge: float = 1e-8,
    ):
        """Initialize Newton.

        Args:
            params: The parameters, in a single group.
            hessian: Maps the flattened parameters to their (k, k) Hessian.
            lr: Scale of the full step.
            damping_threshold: The decrement above which steps are damped;
                0 damps every step and ``inf`` none.
            ridge: Added to the Hessian's diagonal, as a fraction of its mean
                diagonal entry, so a singular Hessian still solves.

        Raises:
            ValueError: If an argument is negative or lr is not positive, or
                there is more than one parameter group.
        """
        if lr <= 0.0:
            raise ValueError(f"lr must be positive; got {lr}.")
        if damping_threshold < 0.0 or ridge < 0.0:
            raise ValueError(
                "damping_threshold and ridge must be nonnegative; got "
                f"{damping_threshold} and {ridge}."
            )
        defaults = {"lr": lr, "damping_threshold": damping_threshold, "ridge": ridge}
        super().__init__(params, defaults)
        if len(self.param_groups) != 1:
            raise ValueError(
                "Newton solves one system over all parameters, so it takes one "
                f"parameter group; got {len(self.param_groups)}."
            )
        self.hessian = hessian

    @ch.no_grad()
    def step(  # type: ignore[override]  # pylint: disable=arguments-renamed
        self, closure: Optional[Callable[[], ch.Tensor]] = None
    ) -> ch.Tensor:
        """Take one Newton step.

        Args:
            closure: Zeroes the gradients, recomputes the loss, backpropagates
                and returns the loss.

        Returns:
            The closure's loss, at the parameters before the step.

        Raises:
            ValueError: If closure is None.
        """
        if closure is None:
            raise ValueError("Newton needs a closure to compute the gradient.")
        with ch.enable_grad():
            loss = closure()
        (group,) = self.param_groups
        params = group["params"]
        flat = torch.nn.utils.parameters_to_vector(params).detach()
        grad = ch.cat(
            [
                ch.zeros(p.numel(), dtype=p.dtype, device=p.device)
                if p.grad is None
                else p.grad.reshape(-1)
                for p in params
            ]
        ).double()
        hess = self.hessian(flat).double()
        hess = hess + group["ridge"] * hess.diagonal().mean() * ch.eye(
            hess.size(0), dtype=hess.dtype, device=hess.device
        )
        direction = ch.linalg.solve(hess, grad)  # pylint: disable=not-callable
        decrement = float((grad @ direction).clamp_min(0.0).sqrt())
        scale = group["lr"]
        if decrement > group["damping_threshold"]:
            scale /= 1.0 + decrement
        offset = 0
        for param in params:
            size = param.numel()
            change = direction[offset : offset + size].view_as(param)
            param.sub_(scale * change.to(param.dtype))
            offset += size
        state = self._state
        state["decrement"] = decrement
        state["step"] = state.get("step", 0) + 1
        state["hessian"], state["scale"] = hess, scale
        return loss

    @property
    def _state(self) -> dict:
        """The state of the group's first parameter, which holds the record."""
        return self.state[self.param_groups[0]["params"][0]]

    @property
    def decrement(self) -> Optional[float]:
        """The last step's Newton decrement, or None before the first."""
        return self._state.get("decrement")

    def decrement_of(self, change: ch.Tensor) -> float:
        """Return the decrement of the last step, had it moved by change.

        A caller that moves the parameters after the step, as a projection
        does, measures the step it kept: ``sqrt(c^T H c) / scale``, which is
        ``decrement`` for the step as taken.

        Args:
            change: The parameters before the step less those after it,
                flattened in group order.

        Raises:
            RuntimeError: Before the first step.
        """
        state = self._state
        if "hessian" not in state:
            raise RuntimeError("Newton has taken no step yet.")
        change = change.reshape(-1).to(state["hessian"].dtype)
        quadratic = (change @ state["hessian"] @ change).clamp_min(0.0)
        return float(quadratic.sqrt()) / state["scale"]

    @property
    def steps(self) -> int:
        """The steps taken."""
        return self._state.get("step", 0)

# Author: pstefanou12@
"""FISTA for the lasso, ``min_c ||y - X c||^2 / (2n) + l1 ||c||_1``.

Accelerated proximal gradient steps (Beck and Teboulle, 2009) of size
``1 / L`` for L the largest eigenvalue of ``X^T X / n``, with the gradient
restart of O'Donoghue and Candes (2015). The duality gap at the dual point
``s r``, for r the residual scaled by s into the dual's feasible set
``||X^T u||_inf <= n l1``, certifies the solution.

The solver holds no intercept and no optimizer: center the data first.

Usage::

    solver = Fista(X, y, l1=0.1)
    solver.start()
    while not solver.converged(1e-8):
        solver.step()
    solver.coef
"""

import math
from typing import Optional

import torch as ch

# Keeps the step size finite for an all-zero design.
_MIN_LIPSCHITZ = 1e-12
_MIN_SCALE = 1e-12


def soft_threshold(point: ch.Tensor, threshold: float) -> ch.Tensor:
    """Return ``sign(point) max(|point| - threshold, 0)`` elementwise.

    Args:
        point: Any tensor.
        threshold: The nonnegative amount shrunk toward zero.

    Returns:
        A tensor shaped like point.
    """
    return point.sign() * (point.abs() - threshold).clamp_min(0.0)


def lipschitz_constant(X: ch.Tensor) -> float:  # pylint: disable=invalid-name
    """Return the largest eigenvalue of ``X^T X / n``, floored above zero.

    Args:
        X: The design, shaped (n, p).

    Returns:
        The gradient's Lipschitz constant ``L``.
    """
    spectral = float(ch.linalg.matrix_norm(X, ord=2))  # pylint: disable=not-callable
    return max(spectral**2 / X.size(0), _MIN_LIPSCHITZ)


class Fista:
    """The state of one lasso solve.

    Attributes:
        l1: The penalty on the coefficients' L1 norm.
        coef: The iterate c, shaped (p,).
        objective: The objective at the iterate.
        gap: The duality gap at the iterate.
        steps: The steps taken since ``start``.
    """

    def __init__(
        self,
        X: ch.Tensor,  # pylint: disable=invalid-name
        y: ch.Tensor,
        l1: float,
        lipschitz: Optional[float] = None,
    ):
        """Bind the problem; call ``start`` before stepping.

        Args:
            X: The design, shaped (n, p).
            y: The targets, shaped (n,).
            l1: The penalty, positive.
            lipschitz: ``L`` if already known, since it costs a spectral
                norm; computed from X if None.

        Raises:
            ValueError: If l1 is not positive or the shapes disagree.
        """
        if l1 <= 0.0:
            raise ValueError(f"l1 must be positive; got {l1}.")
        if X.dim() != 2 or y.shape != (X.size(0),):
            raise ValueError(
                f"expected X shaped (n, p) and y shaped (n,); got "
                f"{tuple(X.shape)} and {tuple(y.shape)}."
            )
        self._X: ch.Tensor = X  # pylint: disable=invalid-name
        self._y: ch.Tensor = y
        self.l1: float = l1
        self._lipschitz: float = (
            lipschitz_constant(X) if lipschitz is None else lipschitz
        )
        self.coef: ch.Tensor = ch.zeros(X.size(1), dtype=X.dtype)
        self._z: ch.Tensor = self.coef
        self._t: float = 1.0
        self.objective: float = float("inf")
        self.gap: float = float("inf")
        self.steps: int = 0

    def start(self, coef: Optional[ch.Tensor] = None) -> None:
        """Reset the iterate and the momentum.

        Args:
            coef: The first iterate, shaped (p,); zeros if None.
        """
        p = self._X.size(1)
        self.coef = ch.zeros(p, dtype=self._X.dtype) if coef is None else coef.clone()
        self._z = self.coef.clone()
        self._t = 1.0
        self.steps = 0
        self._measure()

    def state_dict(self) -> dict:
        """Return the iterate, extrapolated point, momentum and step count."""
        return {"coef": self.coef, "z": self._z, "t": self._t, "steps": self.steps}

    def load_state_dict(self, state: dict) -> None:
        """Restore what ``state_dict`` returned and re-measure the iterate.

        Args:
            state: Output of ``state_dict``.
        """
        self.coef, self._z, self._t = state["coef"], state["z"], state["t"]
        self.steps = state["steps"]
        self._measure()

    def step(self) -> None:
        """Take one proximal gradient step, restarting momentum uphill."""
        n = self._X.size(0)
        previous = self.coef
        gradient = self._X.T @ (self._X @ self._z - self._y) / n
        self.coef = soft_threshold(
            self._z - gradient / self._lipschitz, self.l1 / self._lipschitz
        )
        if float((self._z - self.coef) @ (self.coef - previous)) > 0.0:
            self._t = 1.0
            self._z = self.coef
        else:
            t_next = (1.0 + math.sqrt(1.0 + 4.0 * self._t**2)) / 2.0
            self._z = self.coef + (self._t - 1.0) / t_next * (self.coef - previous)
            self._t = t_next
        self.steps += 1
        self._measure()

    def converged(self, tolerance: float) -> bool:
        """Say whether the gap is within tolerance times the objective at 0.

        Args:
            tolerance: The relative duality gap.

        Returns:
            True if the iterate is certified within tolerance.
        """
        return self.gap <= self.gap_bound(tolerance)

    def gap_bound(self, tolerance: float) -> float:
        """Return the gap that ``tolerance`` allows.

        Args:
            tolerance: The gap relative to the objective at zero.
        """
        scale = float(self._y.pow(2).sum()) / (2 * self._X.size(0))
        return tolerance * max(scale, _MIN_SCALE)

    def residual_norm(self) -> float:
        """Return ``||y - X c||_2`` at the iterate."""
        return float((self._y - self._X @ self.coef).norm())

    def _measure(self) -> None:
        """Set the objective and the duality gap at the iterate."""
        n = self._X.size(0)
        residual = self._y - self._X @ self.coef
        self.objective = float(
            residual.pow(2).sum() / (2 * n) + self.l1 * self.coef.abs().sum()
        )
        correlation = float((self._X.T @ residual).abs().max()) / n
        scale = 1.0 if correlation == 0.0 else min(1.0, self.l1 / correlation)
        dual_point = scale * residual
        dual = float(self._y @ dual_point - dual_point.pow(2).sum() / 2) / n
        self.gap = max(self.objective - dual, 0.0)

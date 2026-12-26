# Author: pstefanou12@
"""Primal-dual interior point method for weighted quantile regression.

Solves ``min_c sum_i rho_{tau_i}(y_i - x_i^T c)``, for the check loss
``rho_tau(r) = max(tau r, (tau - 1) r)``, as a linear program by the
Frisch-Newton method (Portnoy and Koenker, 1997) with Mehrotra's
predictor-corrector. The primal is ``min sum_i tau_i u_i + (1 - tau_i) v_i``
over ``u, v >= 0`` with ``X c + u - v = y``. Its dual, shifted by ``1 - tau``
into the unit box, is

    max_a  y^T a   s.t.  X^T a = sum_i (1 - tau_i) x_i,   0 <= a <= 1,

whose equality multiplier is c. Every Newton step solves one p x p system
``X^T D X``, so a step costs ``O(n p^2)``, and the duality gap certifies the
solution. Fold row weights into the rows first, as ``w rho_tau(r) =
rho_tau(w r)`` for ``w >= 0``.

Usage::

    solver = QuantileInteriorPoint(X, y, tau)
    solver.start()
    while not solver.converged(1e-8):
        solver.step()
    solver.coef
"""

import torch as ch

# The fraction of the distance to the boundary a step may cover.
STEP_FRACTION = 0.99995


def step_length(value: ch.Tensor, direction: ch.Tensor) -> float:
    """Return the largest step in (0, 1] keeping ``value + t direction > 0``.

    Args:
        value: A positive tensor.
        direction: A tensor shaped like value.

    Returns:
        1 if no entry shrinks, else the fraction ``STEP_FRACTION`` of the
        distance to the first entry reaching zero, capped at 1.
    """
    shrinking = direction < 0
    if not bool(shrinking.any()):
        return 1.0
    limit = float((-value[shrinking] / direction[shrinking]).min())
    return min(1.0, STEP_FRACTION * limit)


class QuantileInteriorPoint:  # pylint: disable=too-many-instance-attributes
    """The state of one weighted quantile regression solve.

    Attributes:
        coef: The primal iterate c, shaped (p,).
        objective: ``sum_i 2 rho_{tau_i}(y_i - x_i^T c)``, which is
            ``sum_i |y_i - x_i^T c|`` at ``tau = 1/2``.
        gap: The complementarity, relative to ``1 + objective``.
        steps: The steps taken since ``start``.
    """

    def __init__(
        self,
        X: ch.Tensor,  # pylint: disable=invalid-name
        y: ch.Tensor,
        tau: ch.Tensor,
    ):
        """Bind the problem; call ``start`` before stepping.

        Args:
            X: The rows, shaped (n, p), of full column rank, with any
                weights folded in.
            y: The targets, shaped (n,).
            tau: Each row's quantile level in [0, 1], shaped (n,).

        Raises:
            ValueError: If the shapes disagree or a level is outside [0, 1].
        """
        n = X.size(0)
        if X.dim() != 2 or y.shape != (n,) or tau.shape != (n,):
            raise ValueError(
                f"expected X shaped (n, p), y and tau shaped (n,); got "
                f"{tuple(X.shape)}, {tuple(y.shape)} and "
                f"{tuple(tau.shape)}."
            )
        if bool(((tau < 0) | (tau > 1)).any()):
            raise ValueError("tau must lie in [0, 1].")
        self._X: ch.Tensor = X  # pylint: disable=invalid-name
        self._y: ch.Tensor = y
        self._tau: ch.Tensor = tau
        self._b: ch.Tensor = (1.0 - tau) @ X
        self._a: ch.Tensor = ch.full_like(y, 0.5)
        self.coef: ch.Tensor = ch.zeros(X.size(1), dtype=X.dtype)
        self._z: ch.Tensor = ch.zeros_like(y)
        self._v: ch.Tensor = ch.zeros_like(y)
        self.objective: float = float("inf")
        self.gap: float = float("inf")
        self.steps: int = 0

    def start(self) -> None:
        """Start the iterate: a = 1/2, c by least squares.

        The start is dual feasible only at ``tau = 1/2``; elsewhere the
        Newton steps also close the primal residual.
        """
        X, y = self._X, self._y  # pylint: disable=invalid-name
        self._a = ch.full_like(y, 0.5)
        self.coef = ch.linalg.lstsq(X, y).solution  # pylint: disable=not-callable
        residual = y - X @ self.coef
        shift = float(residual.abs().mean()) + 1.0
        self._z = (-residual).clamp_min(0.0) + shift
        self._v = residual.clamp_min(0.0) + shift
        self.steps = 0
        self._measure()

    def residuals(self) -> tuple[float, float]:
        """Return the relative primal and dual residual norms.

        Returns:
            ``||b - X^T a|| / (1 + ||b||)`` and
            ``||y - X c + z - v|| / (1 + ||y||)``.
        """
        primal, dual = self._residual_vectors()
        return (
            float(primal.norm()) / (1.0 + float(self._b.norm())),
            float(dual.norm()) / (1.0 + float(self._y.norm())),
        )

    def converged(self, tolerance: float) -> bool:
        """Say whether the gap and both residuals are within tolerance.

        Args:
            tolerance: Bound on the relative gap and relative residuals.

        Returns:
            True if the iterate is certified.
        """
        primal, dual = self.residuals()
        return self.gap < tolerance and primal <= tolerance and dual <= tolerance

    def step(self) -> None:
        """Take one predictor-corrector Newton step."""
        a, z, v = self._a, self._z, self._v
        s = 1.0 - a
        residuals = self._residual_vectors()
        mu = float(a @ z + s @ v) / (2 * a.numel())
        scaling = 1.0 / (z / a + v / s)

        # Predictor: the affine-scaling step, aiming at zero complementarity.
        da, _, dz, dv = self._newton(residuals, -a * z, -s * v, scaling)
        primal, dual = self._steps(da, dz, dv)
        mu_affine = float(
            (a + primal * da) @ (z + dual * dz) + (s - primal * da) @ (v + dual * dv)
        ) / (2 * a.numel())
        sigma = (mu_affine / mu) ** 3

        # Corrector: center, and cancel the predictor's second-order terms.
        r_lower = sigma * mu - a * z - da * dz
        r_upper = sigma * mu - s * v + da * dv
        da, dc, dz, dv = self._newton(residuals, r_lower, r_upper, scaling)
        primal, dual = self._steps(da, dz, dv)
        self._a = a + primal * da
        self.coef = self.coef + dual * dc
        self._z = z + dual * dz
        self._v = v + dual * dv
        self.steps += 1
        self._measure()

    def _residual_vectors(self) -> tuple[ch.Tensor, ch.Tensor]:
        """Return the primal and dual residual vectors at the iterate."""
        primal = self._b - self._X.T @ self._a
        dual = self._y - self._X @ self.coef + self._z - self._v
        return primal, dual

    def _measure(self) -> None:
        """Set the objective and the relative duality gap at the iterate."""
        residual = self._y - self._X @ self.coef
        self.objective = float(
            (2.0 * self._tau * residual.clamp_min(0.0)).sum()
            + (2.0 * (1.0 - self._tau) * (-residual).clamp_min(0.0)).sum()
        )
        complementarity = float(self._a @ self._z + (1.0 - self._a) @ self._v)
        self.gap = complementarity / (1.0 + self.objective)

    def _newton(
        self,
        residuals: tuple[ch.Tensor, ch.Tensor],
        r_lower: ch.Tensor,
        r_upper: ch.Tensor,
        scaling: ch.Tensor,
    ) -> tuple[ch.Tensor, ch.Tensor, ch.Tensor, ch.Tensor]:
        """Solve the Newton system for (da, dc, dz, dv)."""
        r_primal, r_dual = residuals
        X, a = self._X, self._a  # pylint: disable=invalid-name
        s = 1.0 - a
        q = r_dual + r_lower / a - r_upper / s
        system = X.T @ (scaling[:, None] * X)
        dc = ch.linalg.solve(system, X.T @ (scaling * q) - r_primal)  # pylint: disable=not-callable
        da = scaling * (q - X @ dc)
        return da, dc, (r_lower - self._z * da) / a, (r_upper + self._v * da) / s

    def _steps(
        self, da: ch.Tensor, dz: ch.Tensor, dv: ch.Tensor
    ) -> tuple[float, float]:
        """Return the primal and dual step lengths that keep the iterate interior."""
        a, s = self._a, 1.0 - self._a
        primal = min(step_length(a, da), step_length(s, -da))
        dual = min(step_length(self._z, dz), step_length(self._v, dv))
        return primal, dual

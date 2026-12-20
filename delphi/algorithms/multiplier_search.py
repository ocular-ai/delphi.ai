# Author: pstefanou12@
"""Cutting-plane search on a Lagrange multiplier, as a phase policy.

For ``min_c f(c) s.t. g(c) <= rho`` with g convex, the Lagrangian
``f + lambda g`` has a concave, piecewise linear dual function in lambda.
Each Lagrangian solve at lambda gives a line touching it, from the minimizer's
mass ``f`` and shortfall ``g``. The search keeps a bracket: ``low`` is
infeasible (``g > rho``) and ``high`` is feasible, starting from ``c = 0`` at
lambda = 0 with ``(f, g) = (0, 1)`` and a solve at ``1 / rho``. Each phase
solves at the point where the bracket's two lines meet, and the search
stops once a solve touches that point to within ``tolerance``. Then both ends
minimize the same Lagrangian, on whose minimizers f and g are affine, so the
convex combination of the two meeting the constraint is optimal.

Each phase is one inner solve, so ``max_phases`` is the outer budget, and it
counts the first solve at ``1 / rho``; it is separate from the inner
solver's own iteration limit and tolerances. ``evaluate`` reports a met
search as converged, and an inner solve that did not converge as a stop
that is not: the search ends with the inner solve's diagnostics in the
message, instead of folding an uncertified fit into the bracket.

Usage::

    search = MultiplierSearch(solve, rho=1e-3, dimension=k)
    while True:
        search.solve()
        met = search.evaluate(run)
        if met is not None:
            break
        search.prepare_next()
    coefficients = search.combination()
"""

from collections.abc import Callable
import dataclasses
from typing import Optional

import torch as ch

from delphi.algorithms import convergence
import delphi.training


@dataclasses.dataclass(frozen=True)
class Fit:
    """A Lagrangian minimizer and the diagnostics of the solve that found it.

    Attributes:
        coefficients: The minimizer c.
        mass: The objective ``f(c)``.
        shortfall: The constraint's value ``g(c)``.
        converged: Whether the inner solve certified its minimizer.
        gap: The inner solve's duality gap.
        iterations: The inner solve's iterations.
        primal_residual: The inner solve's relative primal residual.
        dual_residual: The inner solve's relative dual residual.
    """

    coefficients: ch.Tensor
    mass: float
    shortfall: float
    converged: bool = True
    gap: float = 0.0
    iterations: int = 0
    primal_residual: float = 0.0
    dual_residual: float = 0.0


class MultiplierSearch:
    """Search the multiplier of ``min f s.t. g <= rho``, one solve a phase.

    Attributes:
        name: Policy name for run records.
        rho: The constraint's bound.
        multiplier: The multiplier the next solve uses.
        last: The latest solve, with its inner diagnostics, or None.
        low: The infeasible end of the bracket.
        high: The feasible end, or None before the first solve.
    """

    name = "MultiplierSearch"

    def __init__(
        self,
        solve: Callable[[float], Fit],
        *,
        rho: float,
        dimension: int,
        tolerance: float = 1e-4,
    ):
        """Bind the Lagrangian solver and the bracket's start.

        Args:
            solve: Minimizes the Lagrangian at a multiplier, returning its
                ``Fit``; a failed inner solve returns ``converged=False``.
            rho: The constraint's bound, in (0, 1).
            dimension: The coefficients' length, for the start at c = 0.
            tolerance: Relative gap between the lines' meeting value and a
                solve's Lagrangian value at which the search stops.

        Raises:
            ValueError: If rho is outside (0, 1) or tolerance is not positive.
        """
        if not 0.0 < rho < 1.0:
            raise ValueError(f"rho must lie in (0, 1); got {rho}.")
        if tolerance <= 0.0:
            raise ValueError(f"tolerance must be positive; got {tolerance}.")
        self._solve = solve
        self.rho = rho
        self._tolerance = tolerance
        self.low = Fit(ch.zeros(dimension), 0.0, 1.0)
        self.high: Optional[Fit] = None
        self.multiplier = 1.0 / rho
        self.last: Optional[Fit] = None
        self._meeting = 0.0

    def solve(self) -> Fit:
        """Run the inner solve at the current multiplier.

        Returns:
            The fit, also kept as ``last`` for ``evaluate``.
        """
        self.last = self._solve(self.multiplier)
        return self.last

    def evaluate(
        self, run: delphi.training.RunResult
    ) -> Optional[convergence.Convergence]:
        """Fold the phase's solve into the bracket and test the search.

        Call once per phase, after ``solve``.

        Args:
            run: Record of the finished phase.

        Returns:
            Convergence when a solve touches the lines' meeting point or the
            first, feasible solve is no better than c = 0; an unconverged
            ``Convergence`` carrying the inner diagnostics when the inner
            solve failed; else None.

        Raises:
            ValueError: If no solve ran in this phase.
        """
        fit = self.last
        if fit is None:
            raise ValueError("evaluate needs a solve in the phase.")
        self.last = None
        first = self.high is None
        if first:
            self.high = fit
        if not fit.converged:
            return self._failed(fit, run)
        if first:
            if fit.shortfall >= self.low.shortfall:
                return self._met(fit.shortfall - self.low.shortfall, 0.0, run)
            return None
        value = fit.mass + self.multiplier * fit.shortfall
        slack = self._tolerance * (1.0 + abs(self._meeting))
        if value >= self._meeting - slack:
            return self._met(self._meeting - value, slack, run)
        if fit.shortfall > self.rho:
            self.low = fit
        else:
            self.high = fit
        return None

    def settled(self, run: delphi.training.RunResult) -> Optional[str]:
        """Return None: another multiplier can always narrow the bracket."""
        return None

    def prepare_next(self) -> None:
        """Move the multiplier to where the bracket's lines meet."""
        low, high = self.low, self._feasible()
        self.multiplier = (high.mass - low.mass) / (low.shortfall - high.shortfall)
        self._meeting = low.mass + self.multiplier * low.shortfall

    def combination(self) -> ch.Tensor:
        """Return the bracket's combination that meets the constraint.

        Returns:
            Coefficients, with shortfall at most rho when the ends allow.
        """
        low, high = self.low, self._feasible()
        weight = 0.0
        if low.shortfall > high.shortfall:
            weight = min(
                max(
                    (self.rho - high.shortfall) / (low.shortfall - high.shortfall),
                    0.0,
                ),
                1.0,
            )
        return weight * low.coefficients + (1.0 - weight) * high.coefficients

    def _feasible(self) -> Fit:
        """Return the feasible end, raising before the first solve."""
        if self.high is None:
            raise ValueError("no solve has run.")
        return self.high

    def _met(
        self, value: float, tolerance: float, run: delphi.training.RunResult
    ) -> convergence.Convergence:
        """Return the search's convergence record."""
        return convergence.Convergence(
            converged=True,
            criterion=convergence.StopCriterion.MODEL,
            value=value,
            tolerance=tolerance,
            steps=run.iterations,
            message="multiplier",
        )

    def _failed(
        self, fit: Fit, run: delphi.training.RunResult
    ) -> convergence.Convergence:
        """Return the unconverged record of a failed inner solve."""
        return convergence.Convergence(
            converged=False,
            criterion=convergence.StopCriterion.MODEL,
            value=fit.gap,
            tolerance=0.0,
            steps=run.iterations,
            message=(
                f"inner solve at multiplier {self.multiplier:.4g} did not "
                f"converge after {fit.iterations} iterations (gap "
                f"{fit.gap:.2e}, primal residual {fit.primal_residual:.2e}, "
                f"dual residual {fit.dual_residual:.2e})"
            ),
        )

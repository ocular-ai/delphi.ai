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
solver's own iteration limit and tolerances. An inner solve that hit its
limit still narrows the bracket: its fit is approximate rather than wrong,
and ending the search on it gave worse solutions. ``failures`` counts such
solves, and ``evaluate`` names the count when it reports the search met.

Usage::

    search = MultiplierSearch(solve, rho=1e-3, start=torch.zeros(k))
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

from delphi import training
from delphi.algorithms import convergence, phases

# The search's attributes that change between solves.
_STATE = (
    "low",
    "high",
    "multiplier",
    "last",
    "solves",
    "failures",
    "worst_gap",
    "_meeting",
    "_infeasible",
)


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


class MultiplierSearch(phases.PhasePolicy):
    """Search the multiplier of ``min f s.t. g <= rho``, one solve a phase.

    A phase policy rather than an ``Algorithm``: the inner solver makes the
    updates, and the search only chooses the next solve's multiplier.

    Attributes:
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
        start: ch.Tensor,
        tolerance: float = 1e-4,
    ):
        """Bind the Lagrangian solver and the bracket's start.

        Args:
            solve: Minimizes the Lagrangian at a multiplier, returning its
                ``Fit``; a failed inner solve returns ``converged=False``.
            rho: The constraint's bound, in (0, 1).
            start: The zero coefficients, on the solves' device and dtype.
            tolerance: Relative gap between the lines' meeting value and a
                solve's Lagrangian value at which the search stops.

        Raises:
            ValueError: If rho is outside (0, 1) or tolerance is not positive.
        """
        if not 0.0 < rho < 1.0:
            raise ValueError(f"rho must lie in (0, 1); got {rho}.")
        if tolerance <= 0.0:
            raise ValueError(f"tolerance must be positive; got {tolerance}.")
        self._solve: Callable[[float], Fit] = solve
        self.rho: float = rho
        self._tolerance: float = tolerance
        self.low: Fit = Fit(start, 0.0, 1.0)
        self.high: Optional[Fit] = None
        self.multiplier: float = 1.0 / rho
        self.last: Optional[Fit] = None
        self._meeting: float = 0.0
        # The latest solve short of the constraint while no feasible one exists.
        self._infeasible: Optional[Fit] = None
        self.solves: int = 0
        # Inner solves that hit their iteration limit; their fits are used.
        self.failures: int = 0
        self.worst_gap: float = 0.0

    def solve(self) -> Fit:
        """Run the inner solve at the current multiplier.

        Returns:
            The fit, also kept as ``last`` for ``evaluate``.
        """
        self.last = self._solve(self.multiplier)
        return self.last

    def evaluate(self, run: training.RunResult) -> Optional[convergence.Convergence]:
        """Fold the phase's solve into the bracket and test the search.

        Call once per phase, after ``solve``.

        Args:
            run: Record of the finished phase.

        Returns:
            Convergence when a solve touches the lines' meeting point or the
            first feasible solve is no better than c = 0, else None. An inner
            solve that hit its iteration limit is used and counted in
            ``failures``, but kept out of the bracket while it misses the
            constraint and no solve has met it.

        Raises:
            ValueError: If no solve ran in this phase.
        """
        fit = self.last
        if fit is None:
            raise ValueError("evaluate needs a solve in the phase.")
        self.last = None
        self.solves += 1
        if not fit.converged:
            self.failures += 1
            self.worst_gap = max(self.worst_gap, fit.gap)
        if self.high is None:
            # An exact solve at 1 / rho is feasible whenever the constraint is.
            if fit.shortfall > self.rho and not fit.converged:
                self._infeasible = fit
                return None
            self.high = fit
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

    def settled(self, run: training.RunResult) -> Optional[str]:
        """Return None: another multiplier can always narrow the bracket."""
        return None

    def prepare_next(self) -> None:
        """Move the multiplier to where the bracket's lines meet.

        Until a solve meets the constraint, double the multiplier instead.
        """
        if self.high is None and self._infeasible is not None:
            self.multiplier *= 2.0
            return
        low, high = self.low, self._feasible()
        self.multiplier = (high.mass - low.mass) / (low.shortfall - high.shortfall)
        self._meeting = low.mass + self.multiplier * low.shortfall

    def state_dict(self) -> dict:
        """Return the bracket, the multiplier and the counts."""
        return {name: getattr(self, name) for name in _STATE}

    def load_state_dict(
        self, state: dict, previous: Optional[training.RunResult]
    ) -> None:
        """Restore what ``state_dict`` returned; previous is not needed."""
        del previous
        for name in _STATE:
            setattr(self, name, state[name])

    def combination(self) -> ch.Tensor:
        """Return the bracket's combination that meets the constraint.

        Returns:
            Coefficients, with shortfall at most rho when the ends allow; the
            latest solve's when none met the constraint.
        """
        if self.high is None and self._infeasible is not None:
            return self._infeasible.coefficients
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
        self, value: float, tolerance: float, run: training.RunResult
    ) -> convergence.Convergence:
        """Return the search's convergence record."""
        return convergence.Convergence(
            converged=True,
            criterion=convergence.StopCriterion.MODEL,
            value=value,
            tolerance=tolerance,
            steps=run.iterations,
            message=self._summary(),
        )

    def _summary(self) -> str:
        """Name the criterion and any inner solves that hit their limit."""
        if not self.failures:
            return "multiplier"
        return (
            f"multiplier; {self.failures} of {self.solves} inner solves hit "
            f"their iteration limit (worst gap {self.worst_gap:.2e})"
        )

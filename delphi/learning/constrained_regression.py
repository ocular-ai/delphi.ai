# Author: pstefanou12@
"""L1 regression under a hinge constraint, by a search on the multiplier.

Over the span of a design's columns, it solves

    min_c  mean_U |u^T c|   s.t.  mean_P max(1 - x^T c, 0) <= rho,

for rows U and P. Lee, Mehrotra and Zampetakis (2026) call it Constrained
Regression; with a polynomial basis as the design, ``{p >= 1 - sqrt(rho)}``
holds at least ``1 - sqrt(rho)`` of P (their Lemma 4.10).

The Lagrangian at a multiplier ``lambda >= 0`` is
``mean_U |u^T c| + lambda mean_P max(1 - x^T c, 0)``: weighted quantile
regression, at level 1/2 on U with target 0 and level 1 on P with target 1,
which ``L1Regression`` solves exactly. The shortfall falls as lambda rises:
lambda = 0 gives c = 0, and lambda = 1/rho already meets the constraint, as
the constant 1 does with Lagrangian value 1. The dual function is concave
and piecewise linear in lambda, and each solve gives a line touching it, so
a cutting-plane search on the bracket reaches the optimal multiplier in a
few solves (``delphi.algorithms.multiplier_search``). The search is the
model's phase policy: the trainer runs one Lagrangian solve per phase, at
the point where the bracket's two lines meet, and ``max_solves`` caps the
phases, counting the first solve at ``1 / rho``. A solve whose inner
L1 regression hit its iteration limit is still used; the phase's metrics
carry its diagnostics, and the convergence message counts such solves.

Usage::

    regression = ConstrainedRegression(hyperparameters={"rho": 1e-3})
    regression.fit(positive, reference).coef_
"""

import logging
import math
from typing import ClassVar, Optional, cast

import torch as ch

from delphi import callbacks as callbacks_module
from delphi.algorithms import multiplier_search
from delphi.base import papers
from delphi.configs import base
from delphi.configs.learning import (
    constrained_regression as constrained_regression_configs,
)
import delphi.delphi
from delphi.delphi import DelphiModel
from delphi.learning import l1_regression
import delphi.trainer
import delphi.training

logger = logging.getLogger(__name__)


class ConstrainedRegression(  # pylint: disable=too-many-instance-attributes
    DelphiModel[constrained_regression_configs.ConstrainedRegressionConfig]
):
    """L1 regression on U, constrained to fit P from above within rho.

    Attributes:
        coef_: The minimizer c, shaped (k,), set by fit.
        objective_: ``mean_U |u^T c|`` at ``coef_``.
        shortfall_: ``mean_P max(1 - x^T c, 0)`` at ``coef_``.
        procedure: The trainer's record of the search, one phase per solve.
    """

    references: ClassVar[tuple[papers.Paper, ...]] = (papers.LMZ26,)

    defaults = constrained_regression_configs.ConstrainedRegressionConfig
    owns_updates = True

    def __init__(self, *, hyperparameters: base.Hyperparameters = None):
        """Initialize an unfit regression.

        Args:
            hyperparameters: Overrides of ``ConstrainedRegressionConfig``.
        """
        super().__init__(hyperparameters=hyperparameters)
        self.coef_: Optional[ch.Tensor] = None
        self.objective_ = float("inf")
        self.shortfall_ = float("inf")
        # The design in an orthonormal basis, the map back, and the rows'
        # targets and levels: set by fit. The search: set by make_phase_policy.
        self._features = self._to_orthonormal = ch.zeros(0)
        self._targets = self._quantiles = ch.zeros(0)
        self._num_reference = 0
        self._dtype = ch.float32
        self._search: Optional[multiplier_search.MultiplierSearch] = None

    def fit(
        self,
        positive: ch.Tensor,
        reference: ch.Tensor,
        *,
        callbacks: Optional[callbacks_module.Callbacks] = None,
    ) -> "ConstrainedRegression":
        """Solve the constrained regression.

        The rows are solved in the config's dtype, float64, with the
        conversion logged at debug level; ``coef_`` is returned in the dtype
        of positive, as ``L1Regression`` returns it in that of its features.

        Args:
            positive: The rows P, shaped (n, k).
            reference: The rows U, shaped (m, k). Their span must hold the
                constant 1, or the constraint may be infeasible.
            callbacks: Observers local to this fit; see ``delphi.callbacks``.

        Returns:
            self.

        Raises:
            ValueError: If either is not a nonempty matrix, or they differ in
                columns.
        """
        for name, rows in (("positive", positive), ("reference", reference)):
            if rows.dim() != 2 or rows.size(0) == 0:
                raise ValueError(
                    f"{name} must be shaped (n, k) with n > 0; got {tuple(rows.shape)}."
                )
        if positive.size(1) != reference.size(1):
            raise ValueError(
                f"positive has {positive.size(1)} columns and reference "
                f"{reference.size(1)}."
            )
        self._dtype = positive.dtype
        if positive.dtype != self.dtype:
            logger.debug(f"solving in {self.dtype}; the rows are {positive.dtype}.")
        positive, reference = positive.to(self.dtype), reference.to(self.dtype)
        n, m = positive.size(0), reference.size(0)
        # The optimum does not depend on the basis, and one orthonormal
        # under the sample keeps the Newton systems well conditioned. On a
        # small discrete support the columns can be dependent there, so the
        # null directions, which change nothing on the sample, are dropped.
        _, scales, directions = ch.linalg.svd(  # pylint: disable=not-callable
            ch.cat([reference / math.sqrt(m), positive / math.sqrt(n)]),
            full_matrices=False,
        )
        kept = scales > self.hyperparameters.rank_tolerance * scales[0]
        self._to_orthonormal = directions[kept].T / scales[kept]
        self._features = ch.cat([reference, positive]) @ self._to_orthonormal
        self._targets = ch.cat(
            [self._features.new_zeros(m), self._features.new_ones(n)]
        )
        self._quantiles = ch.cat(
            [self._features.new_full((m,), 0.5), self._features.new_ones(n)]
        )
        self._num_reference = m
        # One solve per phase; the L1 section caps each solve's Newton steps.
        self._run_trainer(
            None,
            None,
            callbacks=callbacks,
            config=self.hyperparameters.model_copy(
                update={
                    "iterations": 1,
                    "max_phases": self.hyperparameters.max_solves,
                }
            ),
        )
        return self

    def adopt(self, procedure: delphi.trainer.ProcedureResult) -> None:
        """Combine the final bracket, in the dtype of the rows."""
        super().adopt(procedure)
        self._finish()
        self.coef_ = cast(ch.Tensor, self.coef_).to(self._dtype)

    def make_phase_policy(self) -> multiplier_search.MultiplierSearch:
        """Return the multiplier search the trainer runs, one solve a phase."""
        self._search = multiplier_search.MultiplierSearch(
            self._solve,
            rho=self.hyperparameters.rho,
            dimension=self._features.size(1),
            tolerance=self.hyperparameters.multiplier_tolerance,
        )
        return self._search

    def train_batch(self, batch: object) -> delphi.training.StepResult:
        """Solve the Lagrangian at the search's multiplier.

        Args:
            batch: Unused; the regression holds its own data.

        Returns:
            The solve's objective, in the step result.
        """
        fit = self._current_search().solve()
        return delphi.training.StepResult(
            loss=ch.tensor(fit.mass), updates={"solver": 1}
        )

    def evaluate(self) -> dict:
        """Return the feasible end of the bracket's objective."""
        high = self._current_search().high
        return {"loss": ch.tensor(float("inf") if high is None else high.mass)}

    def run_metrics(self) -> dict:
        """Return the latest solve's objective, shortfall and inner diagnostics."""
        search = self._current_search()
        fit = search.last
        if fit is None:
            return {}
        return {
            "multiplier": search.multiplier,
            "objective": fit.mass,
            "shortfall": fit.shortfall,
            "inner_converged": fit.converged,
            "inner_iterations": fit.iterations,
            "inner_gap": fit.gap,
            "inner_primal_residual": fit.primal_residual,
            "inner_dual_residual": fit.dual_residual,
            "inner_failures": search.failures,
        }

    def _current_search(self) -> multiplier_search.MultiplierSearch:
        """Return the search of the fit in progress."""
        if self._search is None:
            raise ValueError("the search exists only while fit runs.")
        return self._search

    def _solve(self, multiplier: float) -> multiplier_search.Fit:
        """Return the Lagrangian's minimizer at multiplier."""
        m = self._num_reference
        n = self._features.size(0) - m
        # L1Regression's objective is 2 w rho_tau(r): |u^T c| / m on U, and
        # multiplier max(1 - x^T c, 0) / n on P.
        weights = ch.cat(
            [
                self._features.new_full((m,), 1.0 / m),
                self._features.new_full((n,), multiplier / (2 * n)),
            ]
        )
        regression = l1_regression.L1Regression(
            hyperparameters=self.hyperparameters.l1.model_copy(
                # The outer fit's observers do not watch the inner solves.
                update={"callbacks": [], "tqdm": False}
            )
        ).fit(self._features, self._targets, weights, self._quantiles)
        coefficients = cast(ch.Tensor, regression.coef_)
        values = self._features @ coefficients
        return multiplier_search.Fit(
            coefficients,
            float(values[:m].abs().mean()),
            float((1.0 - values[m:]).clamp_min(0.0).mean()),
            converged=regression.converged_,
            gap=regression.gap_,
            iterations=cast(
                delphi.training.ProcedureResult, regression.procedure
            ).iterations,
            primal_residual=regression.primal_residual_,
            dual_residual=regression.dual_residual_,
        )

    def _finish(self) -> None:
        """Set coef_ to the bracket's combination meeting the constraint."""
        combined = self._current_search().combination()
        self.coef_ = self._to_orthonormal @ combined
        values = self._features @ combined
        m = self._num_reference
        self.objective_ = float(values[:m].abs().mean())
        self.shortfall_ = float((1.0 - values[m:]).clamp_min(0.0).mean())

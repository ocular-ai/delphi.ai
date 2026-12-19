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
few solves. The trainer runs the search: each step solves at the point
where the bracket's two lines meet. Once a solve touches that point, the
infeasible and feasible fits both minimize the same Lagrangian, on whose
minimizers the objective and shortfall are affine, so the convex
combination of the two meeting the constraint is optimal. The shortfall's
convexity keeps that combination feasible regardless.

Usage::

    regression = ConstrainedRegression(hyperparameters={"rho": 1e-3})
    regression.fit(positive, reference).coef_
"""

import logging
import math
from typing import ClassVar, NamedTuple, Optional, cast

import torch as ch

from delphi import callbacks as callbacks_module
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


class _Fit(NamedTuple):
    """A Lagrangian minimizer, its L1 mass on U, and its shortfall on P."""

    coefficients: ch.Tensor
    mass: float
    shortfall: float


class ConstrainedRegression(  # pylint: disable=too-many-instance-attributes
    DelphiModel[constrained_regression_configs.ConstrainedRegressionConfig]
):
    """L1 regression on U, constrained to fit P from above within rho.

    Attributes:
        coef_: The minimizer c, shaped (k,), set by fit.
        objective_: ``mean_U |u^T c|`` at ``coef_``.
        shortfall_: ``mean_P max(1 - x^T c, 0)`` at ``coef_``.
        procedure: The trainer's record of the search.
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
        # targets and levels: set by fit. The bracket: set by pre_phase_hook.
        self._features = self._to_orthonormal = ch.zeros(0)
        self._targets = self._quantiles = ch.zeros(0)
        self._num_reference = 0
        self._dtype = ch.float32
        self._low = self._high = _Fit(ch.zeros(0), 0.0, 1.0)
        self._met = False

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
        # The config's iterations cap each L1 solve's Newton steps.
        self._run_trainer(
            None,
            None,
            callbacks=callbacks,
            config=self.hyperparameters.model_copy(
                update={"iterations": self.hyperparameters.max_solves}
            ),
        )
        return self

    def adopt(self, procedure: delphi.trainer.ProcedureResult) -> None:
        """Combine the final bracket, in the dtype of the rows."""
        super().adopt(procedure)
        self._finish()
        self.coef_ = cast(ch.Tensor, self.coef_).to(self._dtype)

    def pre_phase_hook(self) -> None:
        """Bracket the multiplier: c = 0 at 0, and a feasible fit at 1/rho."""
        self._low = _Fit(self._features.new_zeros(self._features.size(1)), 0.0, 1.0)
        self._high = self._solve(1.0 / self.hyperparameters.rho)
        self._met = False

    def train_batch(self, batch: object) -> delphi.training.StepResult:
        """Solve at the meeting point of the bracket's lines, and narrow it.

        Args:
            batch: Unused; the regression holds its own data.

        Returns:
            The feasible fit's objective, in the step result.
        """
        low, high = self._low, self._high
        if high.shortfall >= low.shortfall:
            self._met = True
            return delphi.training.StepResult(
                loss=ch.tensor(self._high.mass), updates={"solver": 1}
            )
        multiplier = (high.mass - low.mass) / (low.shortfall - high.shortfall)
        meeting = low.mass + multiplier * low.shortfall
        fit = self._solve(multiplier)
        slack = self.hyperparameters.multiplier_tolerance * (1.0 + abs(meeting))
        if fit.mass + multiplier * fit.shortfall >= meeting - slack:
            self._met = True
        elif fit.shortfall > self.hyperparameters.rho:
            self._low = fit
        else:
            self._high = fit
        return delphi.training.StepResult(
            loss=ch.tensor(self._high.mass), updates={"solver": 1}
        )

    def should_stop(
        self,
    ) -> tuple[bool, Optional[delphi.delphi.ModelStopReason]]:
        """Stop once a solve touches the meeting point of the lines."""
        stop, reason = super().should_stop()
        if stop:
            return stop, reason
        return self._met, "multiplier" if self._met else None

    def evaluate(self) -> dict:
        """Return the feasible end of the bracket's objective."""
        return {"loss": ch.tensor(self._high.mass)}

    def run_metrics(self) -> dict:
        """Return the objective and shortfall the search ended at."""
        return {"objective": self._high.mass, "shortfall": self._high.shortfall}

    def _solve(self, multiplier: float) -> _Fit:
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
            hyperparameters={
                **self.hyperparameters.model_dump(
                    include=set(l1_regression.L1Regression.defaults.model_fields)
                ),
                # The outer fit's observers do not watch the inner solves.
                "callbacks": [],
                "tqdm": False,
            }
        ).fit(self._features, self._targets, weights, self._quantiles)
        coefficients = cast(ch.Tensor, regression.coef_)
        values = self._features @ coefficients
        return _Fit(
            coefficients,
            float(values[:m].abs().mean()),
            float((1.0 - values[m:]).clamp_min(0.0).mean()),
        )

    def _finish(self) -> None:
        """Set coef_ to the bracket's combination meeting the constraint."""
        low, high = self._low, self._high
        weight = 0.0
        if low.shortfall > high.shortfall:
            weight = min(
                max(
                    (self.hyperparameters.rho - high.shortfall)
                    / (low.shortfall - high.shortfall),
                    0.0,
                ),
                1.0,
            )
        combined = weight * low.coefficients + (1.0 - weight) * high.coefficients
        self.coef_ = self._to_orthonormal @ combined
        values = self._features @ combined
        m = self._num_reference
        self.objective_ = float(values[:m].abs().mean())
        self.shortfall_ = float((1.0 - values[m:]).clamp_min(0.0).mean())

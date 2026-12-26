# Author: pstefanou12@
"""Weighted quantile regression, ``min_c sum_i w_i rho_{tau_i}(y_i - a_i^T c)``.

``rho_tau(r) = max(tau r, (tau - 1) r)`` is the check loss, and each row has
its own level ``tau_i``. At the default ``tau = 1/2`` it is half of ``|r|``,
so the problem is least absolute deviations; at ``tau = 1`` it is the hinge
``max(r, 0)``.

Solved as a linear program by the primal-dual interior point method of
``delphi.algorithms.interior_point``, whose duality gap certifies the
solution. Weights fold into the rows, as ``w rho_tau(r) = rho_tau(w r)`` for
``w >= 0``. The trainer runs the steps: each is one of ``L1Regression``'s
own updates, with no optimizer. ``L1Regression`` is the problem definition:
it validates and weights the rows, and reports the result.
"""

from typing import Optional

import torch as ch

from delphi import callbacks, delphi, training
from delphi.algorithms import convergence, interior_point
from delphi.configs import base
from delphi.configs.algorithms import l1_regression


class L1Regression(  # pylint: disable=too-many-instance-attributes
    delphi.DelphiModel[l1_regression.L1RegressionConfig]
):
    """Weighted least absolute deviations, by an interior point method.

    Given per-row quantile levels, it fits weighted quantile regression.

    Usage::

        regression = L1Regression().fit(X, y, weights)
        regression.coef_, regression.gap_

    Attributes:
        coef_: The minimizer c, shaped (p,), set by fit.
        objective_: ``sum_i 2 w_i rho_{tau_i}(y_i - a_i^T c)`` at the current
            iterate, which is ``sum_i w_i |y_i - a_i^T c|`` at ``tau = 1/2``.
        gap_: The duality gap, relative to ``1 + objective_``.
        primal_residual_: The relative primal residual at the iterate.
        dual_residual_: The relative dual residual at the iterate.
        procedure: The trainer's record of the fit.
    """

    defaults = l1_regression.L1RegressionConfig
    owns_updates = True

    def __init__(self, *, hyperparameters: base.Hyperparameters = None):
        """Initialize an unfit solver.

        Args:
            hyperparameters: Overrides of ``L1RegressionConfig``.
        """
        super().__init__(hyperparameters=hyperparameters)
        self.coef_: Optional[ch.Tensor] = None
        self.objective_: float = float("inf")
        self.gap_: float = float("inf")
        self.primal_residual_: float = float("inf")
        self.dual_residual_: float = float("inf")
        # The dtype coef_ is returned in: that of the rows passed to fit.
        self._dtype: ch.dtype = ch.float32
        # The rows with the weights folded in and their levels, set by fit;
        # the solver, set by pre_phase_hook.
        self._X: ch.Tensor = ch.zeros(0)  # pylint: disable=invalid-name
        self._y: ch.Tensor = ch.zeros(0)
        self._quantiles: ch.Tensor = ch.zeros(0)
        self._solver: Optional[interior_point.QuantileInteriorPoint] = None

    def fit(
        self,
        X: ch.Tensor,  # pylint: disable=invalid-name
        y: ch.Tensor,
        weights: Optional[ch.Tensor] = None,
        quantiles: Optional[ch.Tensor] = None,
        *,
        callbacks: Optional[callbacks.Callbacks] = None,
    ) -> "L1Regression":
        """Fit c to minimize the weighted check loss of the residuals.

        Args:
            X: Features, shaped (n, p), of full column rank.
            y: Targets, shaped (n,).
            weights: Nonnegative row weights, shaped (n,); ones if None.
            quantiles: Each row's level tau in [0, 1], shaped (n,); one half,
                least absolute deviations, if None.
            callbacks: Observers local to this fit; see ``delphi.callbacks``.

        Returns:
            self.

        Raises:
            ValueError: If the shapes disagree, a weight is negative, or a
                level lies outside [0, 1].
        """
        n = X.size(0)
        if y.shape != (n,):
            raise ValueError(f"y must be shaped ({n},); got {tuple(y.shape)}.")
        self._dtype = X.dtype
        X = X.to(self.dtype)
        y = y.to(X)
        weights = ch.ones_like(y) if weights is None else weights.to(y)
        if weights.shape != (n,) or bool((weights < 0).any()):
            raise ValueError(f"weights must be nonnegative and shaped ({n},).")
        quantiles = ch.full_like(y, 0.5) if quantiles is None else quantiles.to(y)
        if quantiles.shape != (n,) or bool(((quantiles < 0) | (quantiles > 1)).any()):
            raise ValueError(f"quantiles must lie in [0, 1] and be shaped ({n},).")
        kept = weights > 0
        self._X = X[kept] * weights[kept, None]
        self._y = y[kept] * weights[kept]
        self._quantiles = quantiles[kept]
        self._run_trainer(None, None, callbacks=callbacks)
        return self

    def adopt(self, procedure: training.ProcedureResult) -> None:
        """Report the iterate in the dtype of the features."""
        super().adopt(procedure)
        self.coef_ = self._interior_point.coef.to(self._dtype)

    @property
    def _interior_point(self) -> interior_point.QuantileInteriorPoint:
        """Return the solver, which pre_phase_hook creates."""
        if self._solver is None:
            raise ValueError("fit the regression before reading its solver.")
        return self._solver

    def pre_phase_hook(self) -> None:
        """Start the interior point solver on the weighted rows."""
        self._solver = interior_point.QuantileInteriorPoint(
            self._X, self._y, self._quantiles
        )
        self._solver.start()
        self._sync()

    def _sync(self) -> None:
        """Copy the solver's objective, gap and residuals."""
        solver = self._interior_point
        self.objective_ = solver.objective
        self.gap_ = solver.gap
        self.primal_residual_, self.dual_residual_ = solver.residuals()

    def train_batch(self, batch: Optional[training.Batch]) -> training.StepResult:
        """Take one predictor-corrector Newton step.

        Args:
            batch: None; the solver holds its own data.

        Returns:
            The objective after the step, in the step result.
        """
        self._interior_point.step()
        self._sync()
        return training.StepResult(
            loss=ch.tensor(self.objective_), updates={"solver": 1}
        )

    def should_stop(self) -> Optional[convergence.Convergence]:
        """Stop once the duality gap and both residuals meet the tolerance."""
        if not self._interior_point.converged(self.hp.tolerance):
            return None
        return convergence.Convergence(
            True,
            convergence.StopCriterion.DUALITY_GAP,
            self.gap_,
            self.hp.tolerance,
            self._interior_point.steps,
        )

    def evaluate(self) -> dict:
        """Return the objective at the iterate."""
        return {"loss": ch.tensor(self.objective_)}

    def run_metrics(self) -> dict:
        """Return the objective, gap and residuals the run ended at."""
        return {
            "objective": self.objective_,
            "gap": self.gap_,
            "primal_residual": self.primal_residual_,
            "dual_residual": self.dual_residual_,
        }

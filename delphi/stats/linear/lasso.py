# Author: pstefanou12@
"""The lasso, ``min_c ||y - X c - b||^2 / (2n) + l1 ||c||_1``.

Solved by FISTA (``delphi.algorithms.fista``) on the centered data, which
fits an unpenalized intercept b. The trainer runs the steps: each is one of
``Lasso``'s own updates, with no optimizer. ``Lasso`` is the problem
definition: it centers the data, sets the penalty and reports the result.

``fit_constrained`` solves the constrained form,
``min ||c||_1 s.t. ||y - X c - b||_2 <= bound``, as the lasso at the
penalty whose residual norm meets the bound, which is nondecreasing in the
penalty.
"""

import math
from typing import Optional

import torch as ch

from delphi import callbacks as callbacks_module
from delphi.algorithms import fista
from delphi.configs import base
from delphi.configs.stats import linear
import delphi.delphi
from delphi.delphi import DelphiModel
import delphi.trainer
import delphi.training

# The constrained form's search starts this far below the smallest penalty
# that zeroes every coefficient.
_PENALTY_RANGE = 1e-4


class Lasso(  # pylint: disable=too-many-instance-attributes
    DelphiModel[linear.LassoConfig]
):
    """The lasso, by accelerated proximal gradient steps.

    Usage::

        lasso = Lasso(0.1).fit(X, y)
        lasso.coef_, lasso.intercept_, lasso.gap_

    Attributes:
        l1: The penalty on the coefficients' L1 norm.
        fit_intercept: Whether to fit an unpenalized intercept.
        coef_: The minimizer c, shaped (p,), set by fit.
        intercept_: The intercept b, a scalar tensor, or None without one.
        objective_: The objective at the current iterate.
        gap_: The duality gap at the current iterate.
        procedure: The trainer's record of the last fit.
    """

    defaults = linear.LassoConfig
    owns_updates = True

    def __init__(
        self,
        l1: float = 1.0,
        fit_intercept: bool = True,
        *,
        hyperparameters: base.Hyperparameters = None,
    ):
        """Initialize an unfit solver.

        Args:
            l1: The penalty, positive.
            fit_intercept: Whether to fit an unpenalized intercept.
            hyperparameters: Overrides of ``LassoConfig``.

        Raises:
            ValueError: If l1 is not positive.
        """
        if l1 <= 0.0:
            raise ValueError(f"l1 must be positive; got {l1}.")
        super().__init__(hyperparameters=hyperparameters)
        self.l1 = l1
        self.fit_intercept = fit_intercept
        self.coef_: Optional[ch.Tensor] = None
        self.intercept_: Optional[ch.Tensor] = None
        self.objective_ = float("inf")
        self.gap_ = float("inf")
        # The centered data and the means it was centered by, set by fit;
        # the solver, set by pre_phase_hook.
        self._X = self._y = self._x_mean = ch.zeros(0)  # pylint: disable=invalid-name
        self._y_mean = 0.0
        self._lipschitz = 1.0
        self._start: Optional[ch.Tensor] = None
        self._solver: Optional[fista.Fista] = None
        self._dtype = ch.float32

    def fit(
        self,
        X: ch.Tensor,  # pylint: disable=invalid-name
        y: ch.Tensor,
        start: Optional[ch.Tensor] = None,
        *,
        callbacks: Optional[callbacks_module.Callbacks] = None,
    ) -> "Lasso":
        """Fit c and b to minimize the penalized squared residuals.

        Args:
            X: Features, shaped (n, p).
            y: Targets, shaped (n,).
            start: The first iterate for c, shaped (p,); zeros if None.
            callbacks: Observers local to this fit; see ``delphi.callbacks``.

        Returns:
            self.

        Raises:
            ValueError: If the shapes disagree.
        """
        self._set_data(X, y)
        return self._optimize(start, X.dtype, callbacks)

    def _optimize(
        self,
        start: Optional[ch.Tensor],
        dtype: ch.dtype,
        callbacks: Optional[callbacks_module.Callbacks] = None,
    ) -> "Lasso":
        """Run the steps on the data _set_data holds, from start."""
        self._start = None if start is None else start.to(self._X)
        self._dtype = dtype
        self._run_trainer(None, None, callbacks=callbacks)
        return self

    def adopt(self, procedure: delphi.trainer.ProcedureResult) -> None:
        """Report the iterate and intercept in the dtype of the features."""
        super().adopt(procedure)
        dtype = self._dtype
        coef = self._fista.coef
        self.coef_ = coef.to(dtype)
        self.intercept_ = None
        if self.fit_intercept:
            intercept = self._y_mean - self._x_mean @ coef
            self.intercept_ = intercept.to(dtype)

    def fit_constrained(
        self,
        X: ch.Tensor,  # pylint: disable=invalid-name
        y: ch.Tensor,
        bound: float,
    ) -> "Lasso":
        """Fit the smallest-L1 c whose residual norm is at most bound.

        Bisects the log penalty, warm-starting each fit at the last, and
        keeps the largest penalty found whose residual meets the bound;
        ``l1`` is set to it.

        Args:
            X: Features, shaped (n, p).
            y: Targets, shaped (n,).
            bound: The bound on ``||y - X c - b||_2``.

        Returns:
            self.

        Raises:
            ValueError: If the shapes disagree, or no coefficients within
                the search's range meet the bound.
        """
        self._set_data(X, y)
        largest = float((self._X.T @ self._y).abs().max()) / X.size(0)
        if largest == 0.0 or float(self._y.norm()) <= bound:
            self.l1 = max(largest, 1e-12)
            return self._optimize(None, X.dtype)
        low, high = math.log(_PENALTY_RANGE * largest), math.log(largest)
        feasible: Optional[tuple[float, ch.Tensor]] = None
        start: Optional[ch.Tensor] = None
        for _ in range(self.hyperparameters.bisection_steps):
            self.l1 = math.exp((low + high) / 2.0)
            start = self._optimize(start, X.dtype).coef_
            if self._residual_norm() <= bound:
                low, feasible = (low + high) / 2.0, (self.l1, self._fista.coef.clone())
            else:
                high = (low + high) / 2.0
        if feasible is None:
            self.l1 = math.exp(low)
            self._optimize(start, X.dtype)
            if self._residual_norm() > bound:
                raise ValueError(
                    f"no lasso fit with l1 >= {self.l1:.3e} has a residual "
                    f"norm within {bound:.4f}; its is {self._residual_norm():.4f}."
                )
            return self
        self.l1 = feasible[0]
        return self._optimize(feasible[1], X.dtype)

    def _set_data(self, X: ch.Tensor, y: ch.Tensor) -> None:  # pylint: disable=invalid-name
        """Center the data when fitting an intercept, and size L."""
        n = X.size(0)
        if X.dim() != 2 or y.shape != (n,):
            raise ValueError(
                f"expected X shaped (n, p) and y shaped (n,); got "
                f"{tuple(X.shape)} and {tuple(y.shape)}."
            )
        features = X.to(self.dtype)
        targets = y.to(device=features.device, dtype=self.dtype)
        self._x_mean = ch.zeros(X.size(1), dtype=self.dtype)
        self._y_mean = 0.0
        if self.fit_intercept:
            self._x_mean = features.mean(0)
            self._y_mean = float(targets.mean())
        self._X = features - self._x_mean  # pylint: disable=invalid-name
        self._y = targets - self._y_mean
        self._lipschitz = fista.lipschitz_constant(self._X)

    @property
    def _fista(self) -> fista.Fista:
        """Return the solver, which pre_phase_hook creates."""
        if self._solver is None:
            raise ValueError("fit the lasso before reading its solver.")
        return self._solver

    def _residual_norm(self) -> float:
        """Return ``||y - X c - b||_2`` at the iterate."""
        return self._fista.residual_norm()

    def pre_phase_hook(self) -> None:
        """Start the solver at the given start, or at zero."""
        self._solver = fista.Fista(self._X, self._y, self.l1, lipschitz=self._lipschitz)
        self._solver.start(self._start)
        self._sync()

    def _sync(self) -> None:
        """Copy the solver's objective and gap."""
        self.objective_ = self._fista.objective
        self.gap_ = self._fista.gap

    def training_state(self) -> dict:
        """Return FISTA's iterate, extrapolated point and momentum."""
        return {"c": self._c, "z": self._z, "t": self._fista_t}

    def load_training_state(self, state: dict) -> None:
        """Take back what ``training_state`` returned, and re-measure it."""
        self._c, self._z, self._fista_t = state["c"], state["z"], state["t"]
        self._measure()

    def train_batch(self, batch: object) -> delphi.training.StepResult:
        """Take one FISTA step.

        Args:
            batch: Unused; the solver holds its own data.

        Returns:
            The objective after the step, in the step result.
        """
        self._fista.step()
        self._sync()
        return delphi.training.StepResult(
            loss=ch.tensor(self.objective_), updates={"solver": 1}
        )

    def should_stop(
        self,
    ) -> tuple[bool, Optional[delphi.delphi.ModelStopReason]]:
        """Stop once the gap is below tolerance times the objective at zero."""
        stop, reason = super().should_stop()
        if stop:
            return stop, reason
        done = self._fista.converged(self.hyperparameters.tolerance)
        return done, "duality_gap" if done else None

    def evaluate(self) -> dict:
        """Return the objective at the iterate."""
        return {"loss": ch.tensor(self.objective_)}

    def run_metrics(self) -> dict:
        """Return the objective and the duality gap the run ended at."""
        return {"objective": self.objective_, "gap": self.gap_}

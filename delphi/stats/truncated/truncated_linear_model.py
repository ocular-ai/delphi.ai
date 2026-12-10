# Author: pstefanou12@
"""Abstract truncated linear model.

The model is ``z = h_W(x) + e``, observed only where the oracle ``phi``
admits it. A subclass names its parameters, its criterion and the convex set
the descent is kept in; the fit through the trainer, by Newton's method or
by projected SGD in radius phases, and the report live here.
"""

import abc
from collections.abc import Callable
import contextlib
import math
from typing import Generic, Optional, TypeVar, cast
import warnings

import torch as ch
import torch.nn
import torch.utils.data

from delphi.base import errors
from delphi.configs import base
from delphi.configs.stats.truncated import linear
from delphi.distributions.truncated import summary
from delphi.models.psgd import PSGDModel
from delphi.optim import newton
from delphi.projection_sets import projection_set
from delphi.sampling import rng
from delphi.stats import linear_model
import delphi.trainer
from delphi.utils import constants, datasets

_TruncatedConfigT = TypeVar(
    "_TruncatedConfigT", bound=linear.TruncatedLinearModelConfig
)


class TruncatedLinearModel(  # pylint: disable=too-many-instance-attributes
    linear_model.LinearModel[_TruncatedConfigT],
    PSGDModel[_TruncatedConfigT],
    Generic[_TruncatedConfigT],
    abc.ABC,
):
    """Newton's method or projected SGD on the truncated NLL of a linear model.

    Subclasses supply ``criterion_parameters``, ``_hessian`` and, to
    constrain the descent, ``_constrained_projection_set``; ``newton_steps``
    polishes a descent with Newton steps.

    The fit starts from ``emp_weight`` when the caller gives one, and from
    the OLS fit otherwise. Under ``optimizer="newton"`` it takes full-sample
    Newton steps, unprojected, until the decrement is within the noise; a
    subclass whose moments are sampled grows their draws each step through
    ``_use_draws``. A Newton fit that stalls, meets a Hessian that is not
    positive definite, or runs out of steps warns with an
    ``EstimationWarning`` and refits by projected SGD. There the radius
    starts at the ``radius`` hyperparameter when set, and otherwise at the
    radius alpha implies, taking alpha = 1 when it is unknown, and
    ``PSGDModel`` runs the phases from there.

    Attributes:
        phi: Truncation oracle over latents shaped (n, m, k), returning a
            mask or a survival probability.
        alpha: Survival probability of the truncation set, or None if
            unknown.
        generator: The source of the fit's randomness, or None.
    """

    # The covariates are correlated, so the Hessian's off-diagonal entries
    # carry curvature and FisherLR reads its eigenvalues.
    independent_coordinates: bool = False

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        phi: Callable,
        alpha: Optional[float] = None,
        fit_intercept: bool = True,
        emp_weight: Optional[ch.Tensor] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize the truncated linear model.

        Args:
            phi: Truncation oracle over latents shaped (n, m, k).
            alpha: Survival probability in (0, 1], or None if unknown.
            fit_intercept: Whether to fit an intercept.
            emp_weight: Start for the descent in place of OLS, shaped
                (d + 1, k) with the intercept as its last row, in the data's
                units.
            hyperparameters: Config overrides, as a mapping or a config.
            generator: The source of the fit's randomness; None draws from
                torch's default generator.

        Raises:
            ValueError: If alpha lies outside (0, 1].
        """
        if alpha is not None and not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must lie in (0, 1]; got {alpha}.")
        super().__init__(
            emp_weight=emp_weight,
            fit_intercept=fit_intercept,
            hyperparameters=hyperparameters,
            generator=generator,
        )
        self.phi = phi
        self.alpha = alpha
        # alpha bounds the radius that holds the truth, so one phase runs.
        self.fixed_radius = alpha is not None
        # Seeds the draws that must repeat on every call, as evaluate's.
        self._fixed_seed = rng.draw_seed(self.generator)
        self.trainer: Optional[delphi.trainer.Trainer] = None
        self._data: Optional[tuple[ch.Tensor, ch.Tensor]] = None
        # Why the Newton fit gave up, which sends it to projected SGD.
        self._newton_failure: Optional[str] = None
        self._polishing = False
        # The weight before the step, and whether a hook moved the step.
        self._step_start: Optional[ch.Tensor] = None
        self._step_moved = False
        self._draws = 0
        self._squared_decrements: list[float] = []

    @abc.abstractmethod
    def criterion_parameters(self, X: ch.Tensor, y: ch.Tensor) -> list:  # pylint: disable=invalid-name
        """Return the criterion's arguments after the prediction and target.

        Called once the parameters exist, with the training data.
        """

    def _calc_emp_model(self, X: ch.Tensor, y: ch.Tensor) -> None:  # pylint: disable=invalid-name
        """Set emp_weight to OLS unless given, and register the weight from it.

        Args:
            X: Design matrix in the descent's coordinates, shaped (n, d + 1)
                with an intercept.
            y: Targets, shaped (n, k).
        """
        if self.emp_weight is None:
            ols = ch.linalg.lstsq(X, y).solution  # pylint: disable=not-callable
            self.emp_weight = ols * self.response_scale / self.covariate_scale
        self.register_weight(self.emp_start.to(X.dtype))

    @property
    def emp_start(self) -> ch.Tensor:
        """emp_weight in the descent's coordinates, shaped (d + 1, k)."""
        k = linear_model.require_fitted(self.k, "k")
        start = self.required_emp_weight.reshape(-1, k)
        if self.fit_intercept and start.size(0) == self.d:
            start = ch.cat([start, ch.zeros(1, k)])
        return start * self.covariate_scale / self.response_scale

    def register_weight(self, weight: ch.Tensor) -> None:
        """Register the trained parameters from a start weight.

        Args:
            weight: The start, shaped (d + 1, k), in the descent's
                coordinates.
        """
        self.register_parameter("weight", torch.nn.Parameter(weight.clone()))

    def _constrained_projection_set(
        self,
        X: ch.Tensor,  # pylint: disable=invalid-name
        y: ch.Tensor,
        radius: float,
    ) -> projection_set.ProjectionSet:
        """Return the convex set the descent is kept in.

        Args:
            X: Design matrix, shaped (n, d + 1) with an intercept.
            y: Targets, shaped (n, k).
            radius: The set's radius.

        Returns:
            The whole space, unless a subclass constrains it.
        """
        del X, y
        return projection_set.Unconstrained(self.emp_start, radius)

    def default_radius(self) -> float:
        """Return the first phase's radius absent the radius hyperparameter.

        A subclass whose projection set scales otherwise with alpha
        overrides it.

        Returns:
            ``1 / alpha``, taking alpha = 1 when it is unknown.
        """
        return 1.0 if self.alpha is None else 1.0 / self.alpha

    def fit(self, X: ch.Tensor, y: ch.Tensor):  # pylint: disable=invalid-name
        """Fit the model to the observed (truncated) samples.

        Args:
            X: Covariates, shaped (n, d).
            y: Responses, shaped (n, k).

        Returns:
            The fitted model.

        Raises:
            TypeError: If X or y is not a tensor.
            ValueError: If their shapes do not describe n > d samples.
        """
        self._check_inputs(X, y)
        self.d, self.k = X.size(1), y.size(1)
        self.covariate_scale = 1.0
        X = self.design_matrix(X)  # pylint: disable=invalid-name
        if self.hyperparameters.scale_covariates:
            # Daskalakis et al. (2020), (4.1): ||x||_2 <= 1 once divided by
            # B sqrt(d), with B the largest entry, the intercept's 1 included.
            self.covariate_scale = float(X.abs().max()) * math.sqrt(X.size(1))
            X = X / self.covariate_scale  # pylint: disable=invalid-name
        if self._newton:
            # Its last steps move the weight below float32's resolution.
            X, y = X.double(), y.double()  # pylint: disable=invalid-name
        self._data = (X, y)
        self._calc_emp_model(X, y)
        self._train(X, y)
        if self._newton_failure is not None:
            warnings.warn(
                f"Newton's method stopped: {self._newton_failure}; refitting "
                "by projected SGD.",
                errors.EstimationWarning,
                stacklevel=2,
            )
            hp = self.hyperparameters
            self.hyperparameters = type(hp)(
                **{**hp.model_dump(exclude_unset=True), "optimizer": "sgd"}
            )
            self.register_weight(self.emp_start.to(X.dtype))
            self._train(X, y)
        return self

    def _train(self, X: ch.Tensor, y: ch.Tensor) -> None:  # pylint: disable=invalid-name
        """Run the trainer from the registered start; note a Newton failure."""
        self._newton_failure, self._polishing = None, False
        self._squared_decrements = []
        self.criterion_params = self.criterion_parameters(X, y)
        self.projection_set, self.radius = None, None
        self.trainer = delphi.trainer.Trainer(self, self.hyperparameters)
        train_loader, val_loader = self._loaders(X, y, self.hyperparameters)
        self.procedure = self.trainer.train_model(train_loader, val_loader)
        last = self.procedure.phases[-1]
        if self._newton and last.stop_reason == constants.StopReason.MAX_ITERATIONS:
            self._newton_failure = f"no convergence in {last.iterations} steps"

    @staticmethod
    def _check_inputs(X: ch.Tensor, y: ch.Tensor) -> None:  # pylint: disable=invalid-name
        """Raise unless X and y are tensors of n > d paired samples."""
        if not isinstance(X, ch.Tensor) or not isinstance(y, ch.Tensor):
            raise TypeError(f"X and y must be tensors; got {type(X)} and {type(y)}.")
        if X.dim() != 2 or y.dim() != 2 or X.size(0) != y.size(0):
            raise ValueError(
                "expected X shaped (n, d) and y shaped (n, k); got "
                f"{tuple(X.size())} and {tuple(y.size())}."
            )
        if X.size(0) <= X.size(1):
            raise ValueError(
                f"need more samples than dimensions; X is {tuple(X.size())}."
            )

    def _loaders(self, X: ch.Tensor, y: ch.Tensor, config):  # pylint: disable=invalid-name
        """Return the training loader, and a validation loader if val > 0.

        Without a validation split, every sample feeds the descent and
        ``evaluate`` scores the iterates on the training set instead.
        """
        if config.val > 0.0:
            return datasets.make_train_and_val(config, X, y, self.generator)
        batch_size = X.size(0) if config.batch_size == -1 else config.batch_size
        dataset = torch.utils.data.TensorDataset(X, y)
        # A full batch's order changes nothing, and a slice takes no copy.
        sampler = (
            [slice(None)]
            if batch_size >= X.size(0)
            else datasets.batch_sampler(
                dataset, batch_size, config.shuffle, self.generator
            )
        )
        train_loader = torch.utils.data.DataLoader(
            dataset, sampler=sampler, batch_size=None, generator=self.generator
        )
        return train_loader, None

    def default_projection_set(self) -> projection_set.ProjectionSet:
        """Return ``_constrained_projection_set``; the whole space if disabled.

        Newton's steps go unprojected: they converge to the sample's MLE,
        which the projection only serves SGD's guarantee to reach.
        """
        hp = self.hyperparameters
        radius = self.default_radius() if hp.radius is None else hp.radius
        if hp.projection_set != "default" or self._newton:
            return projection_set.Unconstrained(self.emp_start, radius)
        X, y = linear_model.require_fitted(self._data, "data")  # pylint: disable=invalid-name
        return self._constrained_projection_set(X, y, radius)

    def pre_phase_hook(self) -> None:
        """Build or resize the projection set, and start the weight inside it."""
        first = self.projection_set is None
        super().pre_phase_hook()
        if first and "weight" in self._parameters:
            feasible_set = linear_model.require_fitted(
                self.projection_set, "projection_set"
            )
            with ch.no_grad():
                self.weight.copy_(feasible_set.project(self.weight))

    def step_post_hook(self, optimizer, args, kwargs) -> None:
        """Project the weight back onto the projection set."""
        with ch.no_grad():
            projected = self.project(self.weight)
            if projected is not self.weight:
                self.weight.copy_(projected)
                self._step_moved = True

    def evaluate(self) -> dict:
        """Return the criterion at the current iterate on the training set.

        Every call draws the same noise, so ``best_`` compares iterates rather
        than Monte Carlo draws, and evaluation leaves the training RNG alone.
        Newton's iterates converge, so its runs skip it.
        """
        if self._newton:
            return {}
        X, y = linear_model.require_fitted(self._data, "data")  # pylint: disable=invalid-name
        with ch.no_grad(), self.fixed_draws():
            return {"loss": self.compute_loss((X, y)).sum()}

    @property
    def _newton(self) -> bool:
        """Whether the current run steps by the newton optimizer."""
        return self.hyperparameters.optimizer.lower() == constants.OptimizerType.NEWTON

    @property
    def _newton_fit(self) -> bool:
        """Whether the current run is a Newton fit, rather than a polish."""
        return self._newton and not self._polishing

    @property
    def _newton_config(self) -> linear.NewtonLinearModelConfig:
        """The config, which a model fit by Newton draws from that config."""
        return cast(linear.NewtonLinearModelConfig, self.hyperparameters)

    def pre_polish_hook(self, result: delphi.trainer.RunResult) -> None:
        """Note the polish, whose fixed steps skip the stop rule."""
        self._polishing = True
        super().pre_polish_hook(result)

    def _moments_exact(self) -> bool:
        """Return whether the criterion's moments are exact on phi."""
        return False

    def _use_draws(self, draws: int) -> None:
        """Estimate the criterion's and Hessian's moments from draws per sample.

        Called before each Newton step whose moments are sampled; a subclass
        whose sampler takes no draw count need not override it.
        """
        self._draws = draws

    def _begin_newton_step(self) -> None:
        """Start a Newton step, of a fit or a polish; a subclass may reset state."""

    def step_pre_hook(self, optimizer, args, kwargs) -> None:
        """Before a Newton step, note the weight and double the draws."""
        if self._newton:
            self._begin_newton_step()
        if not self._newton_fit:
            return
        self._step_start = self.weight.detach().clone()
        self._step_moved = False
        if not self._moments_exact():
            hp = self._newton_config
            steps = cast(newton.Newton, optimizer).steps
            self._use_draws(
                min(hp.newton_initial_samples * 2**steps, hp.newton_max_samples)
            )

    def should_stop(self) -> tuple[bool, Optional[str]]:
        """Stop a Newton fit once its decrement is within the noise.

        The squared decrement estimates twice the NLL above the optimum,
        whose statistical scale is ``k / n``. Sampled moments add noise of
        about ``2 k / (n m)`` at m draws per sample, so the fit stops below
        the larger of ``newton_decrement_tol k / n`` and that noise, once the
        noise is below the former or the draws at their cap. Exact moments
        converge quadratically, so their fit stops below the former's
        square. A step a hook moved is measured as kept. Three steps
        without a new least decrement, with the draws at their cap, stall
        the fit.
        """
        if not self._newton_fit or not isinstance(self.optimizer, newton.Newton):
            return False, None
        if self._newton_failure is not None:
            return True, "newton_failure"
        decrement = self.optimizer.decrement
        if decrement is None:
            return False, None
        if self._step_moved:
            start = linear_model.require_fitted(self._step_start, "step start")
            decrement = self.optimizer.decrement_of(start - self.weight.detach())
        hp = self._newton_config
        X, _ = linear_model.require_fitted(self._data, "data")  # pylint: disable=invalid-name
        k, n = self.weight.numel(), X.size(0)
        scale = hp.newton_decrement_tol * k / n
        exact = self._moments_exact()
        capped = exact or self._draws >= hp.newton_max_samples
        if exact:
            tol = scale**2
        else:
            noise = 2.0 * k / (n * self._draws)
            tol = max(scale, noise) if capped else (scale if noise <= scale else 0.0)
        history = self._squared_decrements
        history.append(decrement**2)
        if decrement**2 < tol:
            return True, "newton_decrement"
        if capped and len(history) > 3 and min(history[-3:]) >= min(history[:-3]):
            self._newton_failure = "the decrement stalled"
            return True, "newton_failure"
        return False, None

    def _estimate(self, name: constants.Estimator) -> Optional[ch.Tensor]:
        """Return one of final_run's iterate estimates.

        A Newton fit's iterates converge rather than hover around the
        optimum, so every estimate is its last. Without evaluation, as in a
        polish, ``best`` is the last iterate too.
        """
        run = self.final_run
        if run.stage != delphi.trainer.POLISH and (
            cast(base.DelphiConfig, run.config).optimizer.lower()
            == constants.OptimizerType.NEWTON
        ):
            return run.final_params
        params = super()._estimate(name)
        return run.final_params if params is None else params

    def fixed_draws(self) -> contextlib.AbstractContextManager:
        """Return a block that draws the same noise on every entry."""
        return rng.seeded(self._fixed_seed)

    @property
    def emp_coef_(self) -> Optional[ch.Tensor]:
        """Coefficients of emp_weight, the descent's start."""
        return linear_model.LinearModel.coefficients(self, self.emp_start.flatten())[0]

    @property
    def emp_intercept_(self) -> Optional[ch.Tensor]:
        """Intercept of emp_weight, the descent's start."""
        return linear_model.LinearModel.coefficients(self, self.emp_start.flatten())[1]

    @property
    def theta(self) -> ch.Tensor:
        """The trained weight, which FisherLR re-measures curvature at."""
        return self.weight

    def hessian(self, theta: Optional[ch.Tensor] = None) -> ch.Tensor:
        """Return the NLL's mean Hessian over the data, by default at the iterate.

        In a Newton fit, a Hessian that is not positive definite fails the
        fit, and the identity stands in for it so the step still solves.
        """
        X, _ = linear_model.require_fitted(self._data, "data")  # pylint: disable=invalid-name
        weight = self.weight.detach() if theta is None else theta
        k = linear_model.require_fitted(self.k, "k")
        with rng.fork(self.generator):
            hess = self._hessian(X, weight.reshape(-1, k))
        if self._newton_fit:
            _, info = ch.linalg.cholesky_ex(hess)  # pylint: disable=not-callable
            if int(info) != 0 or not bool(ch.isfinite(hess).all()):
                self._newton_failure = "the Hessian is not positive definite"
                return ch.eye(hess.size(0), dtype=hess.dtype)
        return hess

    @abc.abstractmethod
    def _hessian(self, X: ch.Tensor, weight: ch.Tensor) -> ch.Tensor:  # pylint: disable=invalid-name
        """Return the NLL's mean Hessian over X's rows at weight, shaped (d, k)."""

    def summary(self) -> str:
        """Return a plain-text report on the fit.

        Returns:
            The report, ready to print.

        Raises:
            RuntimeError: If called before fit.
        """
        if self.procedure is None:
            raise RuntimeError(
                f"{type(self).__name__} has not been fit; call fit first."
            )
        return summary.frame(
            str(self),
            [
                ("Data", self._summary_data()),
                ("Procedure", self._summary_procedure()),
                ("Estimates", self._summary_estimates()),
            ],
        )

    def _summary_data(self) -> list[tuple[str, str]]:
        X, _ = linear_model.require_fitted(self._data, "data")  # pylint: disable=invalid-name
        alpha = "unknown" if self.alpha is None else f"{self.alpha:.4f}"
        return [
            ("samples", str(X.size(0))),
            ("covariates", str(self.d)),
            ("outputs", str(self.k)),
            ("survival mass (alpha)", alpha),
        ]

    def _summary_procedure(self) -> list[tuple[str, str]]:
        procedure = linear_model.require_fitted(self.procedure, "procedure")
        rows = [
            (
                "descent",
                f"{procedure.iterations} steps over {len(procedure.phases)} "
                f"phase(s), {procedure.seconds:.2f}s; {procedure.stop_reason}",
            )
        ]
        if procedure.polish is not None:
            rows.append(
                (
                    "polish",
                    f"{procedure.polish.iterations} Newton steps, "
                    f"{procedure.polish.seconds:.2f}s",
                )
            )
        radius = "none" if self.radius is None else f"{self.radius:.4f}"
        rows.append(("projection radius", radius))
        rows.append(("projections", str(sum(procedure.series("projections")))))
        return rows

    def _summary_estimates(self) -> list[tuple[str, str]]:
        rows = []
        for name in constants.Estimator:
            rows.append(
                (f"{name}_coef_", summary.tensor(getattr(self, f"{name}_coef_")))
            )
            if self.fit_intercept:
                rows.append(
                    (
                        f"{name}_intercept_",
                        summary.tensor(getattr(self, f"{name}_intercept_")),
                    )
                )
        rows.append(("emp_coef_", summary.tensor(self.emp_coef_)))
        if self.fit_intercept:
            rows.append(("emp_intercept_", summary.tensor(self.emp_intercept_)))
        return rows

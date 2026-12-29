# Author: pstefanou12@
"""Abstract truncated linear model.

The model is ``z = h_W(x) + e``, observed only where the oracle ``phi``
admits it. A subclass names its parameters, its criterion and the convex set
the descent is kept in; projected SGD through the trainer, the radius phases
and the report live here.
"""

import abc
from collections.abc import Callable
import contextlib
import copy
import math
from typing import Any, ClassVar, Generic, Optional, TypeVar, cast

import torch as ch
from torch import nn
from torch.utils import data

from delphi import callbacks, training
from delphi.algorithms import phases, widening_sublevel
from delphi.algorithms import summary as algorithm_summary
from delphi.configs import base, optimizers
from delphi.configs.models import projected
from delphi.configs.stats.truncated import linear
from delphi.distributions.truncated import summary
from delphi.projection_sets import projection_set
from delphi.sampling import rng
from delphi.stats import linear_model
from delphi.utils import constants, datasets

# The most a fit multiplies its sampler's draws by, as a power of two.
_MAX_DRAW_DOUBLINGS = 6

_TruncatedConfigT = TypeVar(
    "_TruncatedConfigT", bound=linear.TruncatedLinearModelConfig
)


class TruncatedLinearModel(  # pylint: disable=too-many-instance-attributes
    linear_model.LinearModel[_TruncatedConfigT],
    Generic[_TruncatedConfigT],
    abc.ABC,
):
    """A linear model fit on its truncated NLL, with an optional projection.

    Subclasses supply ``criterion_parameters``, ``_hessian`` and, to
    constrain the descent, ``_constrained_projection_set``; ``newton_steps``
    adds ``StatisticalModel.refine`` after the descent.

    The descent starts from ``emp_weight`` when the caller gives one, and
    from the OLS fit otherwise. The radius starts at the ``radius``
    hyperparameter when set, and otherwise at the radius alpha implies,
    taking alpha = 1 when it is unknown. The ``phases`` section widens it
    from there.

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
    # Factor widening a first set that leaves out the start, until it is in.
    START_RADIUS_GROWTH: ClassVar[float] = 1.5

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
        self.radius: Optional[float] = None
        self.projection_set: Optional[projection_set.ProjectionSet] = None
        # Seeds the draws that must repeat on every call, as evaluate's.
        self._fixed_seed = rng.draw_seed(self.generator)
        self._train_loader: Optional[data.DataLoader] = None
        self._data: Optional[tuple[ch.Tensor, ch.Tensor]] = None
        self.sampler: Any = None
        # The last step's squared decrement, and the doublings so far.
        self._last_decrement: float = math.inf
        self._draw_doublings: int = 0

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
        self.register_weight(self.emp_start)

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
        # torch flattens parameters by view, which a transposed start rejects.
        start = weight.clone(memory_format=ch.contiguous_format)
        self.register_parameter("weight", nn.Parameter(start))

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

    def fit(
        self,
        X: ch.Tensor,  # pylint: disable=invalid-name
        y: ch.Tensor,
        *,
        callbacks: Optional[callbacks.Callbacks] = None,
    ):
        """Fit the model to the observed (truncated) samples.

        Args:
            X: Covariates, shaped (n, d).
            y: Responses, shaped (n, k).
            callbacks: Observers local to this fit; see ``delphi.callbacks``.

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
        if self.hp.scale_covariates:
            # Daskalakis et al. (2020), (4.1): ||x||_2 <= 1 once divided by
            # B sqrt(d), with B the largest entry, the intercept's 1 included.
            self.covariate_scale = float(X.abs().max()) * math.sqrt(X.size(1))
            X = X / self.covariate_scale  # pylint: disable=invalid-name
        self._data = (X, y)
        self._calc_emp_model(X, y)
        self.criterion_params = self.criterion_parameters(X, y)
        self.projection_set, self.radius = None, None
        train_loader, val_loader = self._loaders(X, y, self.hp)
        self._train_loader = train_loader
        self._last_decrement, self._draw_doublings = math.inf, 0
        sampler = self.sampler
        try:
            self._run_trainer(train_loader, val_loader, callbacks=callbacks)
        finally:
            self._use_sampler(sampler)
        return self

    def _use_sampler(self, sampler: Any) -> None:
        """Estimate the loss with another sampler."""
        self.criterion_params = [
            sampler if param is self.sampler else param
            for param in self.criterion_params
        ]
        self.sampler = sampler

    def step_post_hook(self, optimizer, args, kwargs) -> None:
        """Double a fit's draws once their noise stalls its decrement.

        A converging decrement shrinks by far more than half a step, so one
        that does not, above the tolerance, measures the draws' noise.
        """
        super().step_post_hook(optimizer, args, kwargs)
        squared = self.squared_decrement(optimizer)
        if squared is None:
            return
        stalled = max(self._last_decrement / 2, self.decrement_tolerance()) < squared
        self._last_decrement = squared
        if (
            stalled
            and self._draw_doublings < _MAX_DRAW_DOUBLINGS
            and hasattr(self.sampler, "num_samples")
        ):
            self._multiply_draws(2)
            self._draw_doublings += 1

    def _multiply_draws(self, factor: int) -> None:
        """Sample from a copy with more draws, as callers may share a sampler."""
        grown = copy.copy(self.sampler)
        grown.num_samples *= factor
        self._use_sampler(grown)

    def training_state(self) -> dict:
        """Return how far the draws have grown, and the last decrement."""
        return {"doublings": self._draw_doublings, "decrement": self._last_decrement}

    def load_training_state(self, state: dict) -> None:
        """Take back what ``training_state`` returned."""
        if state["doublings"] > self._draw_doublings:
            self._multiply_draws(2 ** (state["doublings"] - self._draw_doublings))
        self._draw_doublings = state["doublings"]
        self._last_decrement = state["decrement"]

    def make_phase_policy(self, hp: base.DelphiConfig) -> phases.PhasePolicy:
        """Return the policy the config's ``phases`` section names.

        Args:
            hp: The procedure's validated config.

        Returns:
            A new policy, holding the state of one procedure.
        """
        return widening_sublevel.select(cast(projected.ProjectedModelConfig, hp), self)

    def adopt(self, procedure: training.ProcedureResult) -> None:
        """Take the record, then refine the fit with Newton steps."""
        super().adopt(procedure)
        if self._train_loader is not None:
            self.refine(self._train_loader)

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
        dataset = data.TensorDataset(X, y)
        train_loader = data.DataLoader(
            dataset,
            sampler=datasets.batch_sampler(
                dataset, batch_size, config.shuffle, self.generator
            ),
            batch_size=None,
            generator=self.generator,
        )
        return train_loader, None

    def default_projection_set(self) -> projection_set.ProjectionSet:
        """Construct the default set from the observed design and targets."""
        radius = self.default_radius() if self.hp.radius is None else self.hp.radius
        X, y = linear_model.require_fitted(self._data, "data")  # pylint: disable=invalid-name
        return self._constrained_projection_set(X, y, radius)

    project_initial = True

    def project_parameters(self, project: Callable[[ch.Tensor], ch.Tensor]) -> None:
        """Project the regression weight in its native matrix shape."""
        projected = project(self.weight)
        if projected is not self.weight:
            self.weight.copy_(projected)

    def evaluate(self) -> dict:
        """Return the criterion at the current iterate on the training set.

        Every call draws the same noise, so ``best_`` compares iterates rather
        than Monte Carlo draws, and evaluation leaves the training RNG alone.
        """
        X, y = linear_model.require_fitted(self._data, "data")  # pylint: disable=invalid-name
        with ch.no_grad(), self.fixed_draws():
            return {"loss": self.compute_loss((X, y)).sum()}

    def _estimate(self, name: constants.Estimator) -> Optional[ch.Tensor]:
        """Return one of final_run's iterate estimates.

        Newton's iterates converge, so its best is its last: the noise in a
        sampled loss would otherwise pick an earlier one.
        """
        if name == constants.Estimator.BEST and self.solves_curvature:
            return self.final_run.final_params
        return super()._estimate(name)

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
        """Return the NLL's mean Hessian over the data, by default at the iterate."""
        X, _ = linear_model.require_fitted(self._data, "data")  # pylint: disable=invalid-name
        weight = self.weight.detach() if theta is None else theta
        k = linear_model.require_fitted(self.k, "k")
        with rng.fork(self.generator):
            return self._hessian(X, weight.reshape(-1, k))

    def decrement_tolerance(self) -> float:
        """Return the squared Newton decrement at which the fit has converged."""
        X, _ = linear_model.require_fitted(self._data, "data")  # pylint: disable=invalid-name
        return self.hp.config_as(optimizers.NewtonConfig).statistical_tolerance(
            self.weight.numel(), X.size(0)
        )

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
        trainer = linear_model.require_fitted(self.trainer, "trainer")
        rows = algorithm_summary.optimization(procedure, trainer.plan.algorithm)
        if self.refinement is not None:
            rows.append(
                (
                    "refinement",
                    f"{self.refinement.iterations} Newton steps, "
                    f"{self.refinement.seconds:.2f}s",
                )
            )
        radius = "none" if self.radius is None else f"{self.radius:.4f}"
        rows.append(("projection radius", radius))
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

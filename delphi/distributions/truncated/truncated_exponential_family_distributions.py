# Author: pstefanou12@
"""Parent class for truncated exponential distribution model classes.

Constructed with ``phi=None``, a family first learns the truncation set from
its sample, as Lee, Mehrotra and Zampetakis (2024) do, then fits as if the
learned set were known. The reference distribution of their set learner is
the family's untruncated fit to the sample.
"""

import abc
from collections.abc import Callable
import functools
import logging
import math
from typing import Any, ClassVar, Generic, Optional, TypeVar, Union, cast

import torch as ch
import torch.distributions
import torch.distributions.constraints
import torch.distributions.transforms
import torch.utils.data

from delphi.base import papers
from delphi.configs import base as base_configs
from delphi.configs.distributions.truncated import exponential_family
from delphi.distributions.truncated import distributions, losses, summary
from delphi.models.psgd import PSGDModel
from delphi.optim import newton
import delphi.oracle
from delphi.probability.exponential_family import exponential_family_distribution
from delphi.projection_sets import sublevel
from delphi.sampling import rng
from delphi.torchnomials import empirical, hermite, laguerre, polynomial, transformed
import delphi.trainer
import delphi.truncation_set
from delphi.utils import constants, datasets, helpers

# Called as dist(theta, dims) in losses.py on every step.
DistributionFactory = Callable[[ch.Tensor, int], torch.distributions.Distribution]

SufficientStatistic = Callable[[ch.Tensor], ch.Tensor]


# Draws backing mass_on_set.
MASS_DRAWS = 20000

# The set learner's degree when unset: the largest up to the cap whose basis
# has at most the budget of terms, since each L1 step solves a system that
# size. Below degree 4 the L1 fit left a halved normal at the constant 1.
DEFAULT_TRUNCATION_SET_DEGREE = 4
TRUNCATION_SET_MAX_TERMS = 250

_T = TypeVar("_T")


def _flatten_draws(
    dist: torch.distributions.Distribution,
    generator: Optional[ch.Generator] = None,
) -> torch.distributions.Distribution:
    """Return dist with each draw flattened to a vector, so n draw as (n, d).

    The set learners and oracles take (n, d) batches, but some families draw
    matrices or carry a batch shape. A probe draw sets the shape, since
    ``Wishart`` reports a matrix event but samples vech rows.

    Args:
        dist: A distribution of any batch and event shape.
        generator: The source of the probe draw.

    Returns:
        A distribution whose n draws are shaped (n, d).
    """
    draw = rng.sample(dist, (), generator)
    if draw.dim() == 1:
        return dist
    if dist.batch_shape:
        dist = torch.distributions.Independent(dist, len(dist.batch_shape))
    return torch.distributions.TransformedDistribution(
        dist,
        torch.distributions.transforms.ReshapeTransform(
            draw.shape, ch.Size([draw.numel()])
        ),
    )


_ConfigT = TypeVar(
    "_ConfigT", bound=exponential_family.TruncatedExponentialFamilyDistributionConfig
)


# Halvings locating where a step leaves the domain: 2^-30 of the step.
_BOUNDARY_BISECTIONS = 30


class TruncatedExponentialFamilyDistribution(  # pylint: disable=too-many-instance-attributes
    PSGDModel[_ConfigT],
    distributions.Distribution[_ConfigT],
    Generic[_ConfigT],
    abc.ABC,
):
    """Base class for truncated exponential family distribution models.

    Concrete subclasses either set the ``family`` class attribute to their
    exponential family class, or override ``_build_distribution`` when the
    family takes an argument fixed at construction.

    Each name in ``estimate_suffixes`` gets ``best_``, ``final_``, ``ema_``
    and ``avg_`` properties, reading that iterate through ``_canonical``,
    unless the class already defines them.

    Attributes:
        phi (Callable): Truncation set oracle; the learned one after ``fit``
            when the model was constructed without one.
        learns_truncation_set (bool): Whether ``fit`` learns the set, as it
            does when the model is constructed without phi.
        truncation_set_: The learned set, set by ``fit``.
        alpha (float): Survival probability lower bound.
        dims (int): Width of a sample, set by ``fit``.
        family: The exponential family class, when it takes no argument
            fixed at construction.
        dist: Builds the family's distribution from ``(theta, dims)``; set
            by ``fit``.
        calc_suff_stat (Callable): Sufficient-statistic function for ``dist``,
            resolved alongside it.
        criterion: NLL loss function applied during training.
        criterion_params (list): Extra parameters passed to criterion.
        best_params: Best natural parameters found across all training phases.
        best_loss: Loss value at best parameters.
        final_params: Natural parameters at the end of the last phase.
        final_loss: Loss value at final parameters.
        ema_params: Exponential moving-average natural parameters.
        avg_params: Running-average natural parameters.
        train_loader_: Training data loader, set during fit.
        val_loader_: Validation data loader, set during fit.
        nll_init: Non-truncated NLL at the empirical initialization theta_0,
            the level the sublevel-set projection's budget, ``radius``, is
            above.
    """

    references: ClassVar[tuple[papers.Paper, ...]] = (
        papers.LWZ23,
        papers.LMZ24,
        papers.KKT25,
    )

    # Cov[T(z)] is diagonal up to sampling noise for a product family, so
    # FisherLR.spectrum reads the diagonal rather than eigenvalues.
    independent_coordinates: bool = True

    family: ClassVar[
        Optional[type[exponential_family_distribution.ExponentialFamilyDistribution]]
    ] = None

    dist: DistributionFactory

    # Created by register_parameter in _calc_emp_model, which mypy cannot see.
    theta: torch.nn.Parameter

    # Suffixes of the canonical estimates, in _canonical's order, so that
    # f"avg_{suffix}" names one. Read by summary().
    estimate_suffixes: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Add the estimate properties the subclass does not define."""
        super().__init_subclass__(**kwargs)
        for index, suffix in enumerate(cls.estimate_suffixes):
            for estimator in constants.Estimator:
                name = f"{estimator}_{suffix}"
                if not hasattr(cls, name):
                    setattr(cls, name, _estimate_property(estimator, index))

    def __init__(
        self,
        phi: Optional[Callable],
        alpha: Optional[float] = None,
        *,
        hyperparameters: base_configs.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize TruncatedExponentialFamilyDistribution.

        Args:
            phi: Truncation set oracle; None learns it from the sample.
            alpha: Survival probability in (0, 1]; estimated from phi at the
                empirical initialization when omitted.
            hyperparameters: Config overrides, as a mapping or a config.
            generator: The source of the fit's randomness; None draws from
                torch's default generator.

        Raises:
            ValueError: If alpha is given and lies outside (0, 1).
        """
        super().__init__(hyperparameters=hyperparameters, generator=generator)
        self.logger = logging.getLogger(type(self).__module__)
        self.phi = phi
        self.learns_truncation_set = phi is None
        self.truncation_set_: Optional[delphi.oracle.Oracle] = None
        if alpha is not None and not 0.0 < alpha < 1.0:
            raise ValueError(
                "alpha is the survival probability and must lie in (0, 1); got "
                f"{alpha}. alpha=1 claims nothing was truncated, which leaves "
                "the procedure nothing to correct for: fit the family directly, "
                "or omit alpha to fall back on min_radius."
            )
        self.alpha = alpha
        # alpha bounds the radius that holds the truth, so one phase runs.
        self.fixed_radius = alpha is not None
        # The sample's width, which fit reads.
        self.dims = 0
        self.criterion = losses.TruncatedExponentialFamilyDistributionNLL.apply

        self.best_params: Optional[ch.Tensor] = None
        self.best_loss: Optional[ch.Tensor] = None
        self.final_params: Optional[ch.Tensor] = None
        self.final_loss: Optional[ch.Tensor] = None
        self.ema_params: Optional[ch.Tensor] = None
        self.avg_params: Optional[ch.Tensor] = None

        # Attributes initialized during fit.
        self.train_loader_: Optional[torch.utils.data.DataLoader] = None
        self.val_loader_: Optional[torch.utils.data.DataLoader] = None
        self.trainer: Optional[delphi.trainer.Trainer] = None
        self.procedure: Optional[delphi.trainer.ProcedureResult] = None
        self.n_samples_: Optional[int] = None
        self._emp_theta: Optional[ch.Tensor] = None
        # The projection's level, set once the start point is final.
        self.nll_init: Optional[float] = None
        self._previous_phase_loss: Optional[float] = None
        # The inverse curvature each step multiplies the gradient by, when
        # the config asks for preconditioning; set per run.
        self._preconditioner: Optional[ch.Tensor] = None
        self._gradient_hook: Optional[ch.utils.hooks.RemovableHandle] = None
        # Theta before the current step, which the step falls back toward.
        self._step_start: Optional[ch.Tensor] = None
        # Rejection draws behind each gradient and Hessian; Newton grows them.
        self._draws = self.hyperparameters.num_samples
        self._warm_starting = False
        # Whether the last step's projection moved theta.
        self._projected = False

    @property
    def emp_theta(self) -> ch.Tensor:
        """The start point, which ``_calc_emp_model`` sets.

        Raises:
            RuntimeError: Before ``_calc_emp_model`` has run.
        """
        return _required(self._emp_theta, "emp_theta")

    @emp_theta.setter
    def emp_theta(self, value: ch.Tensor) -> None:
        self._emp_theta = value

    @property
    def best_(self) -> torch.distributions.Distribution:
        """The fitted distribution at the lowest-loss iterate."""
        return self._distribution_at(self.best_params, "best_params")

    @property
    def final_(self) -> torch.distributions.Distribution:
        """The fitted distribution at the last iterate."""
        return self._distribution_at(self.final_params, "final_params")

    @property
    def ema_(self) -> torch.distributions.Distribution:
        """The fitted distribution at the exponential moving average."""
        return self._distribution_at(self.ema_params, "ema_params")

    @property
    def avg_(self) -> torch.distributions.Distribution:
        """The fitted distribution at the running average."""
        return self._distribution_at(self.avg_params, "avg_params")

    def _distribution_at(
        self, theta: Optional[ch.Tensor], name: str
    ) -> torch.distributions.Distribution:
        """Return the family's distribution at an iterate that fit sets."""
        return self.dist(_required(theta, name).detach(), self.dims)

    @property
    def _unvalidated_dist(self) -> DistributionFactory:
        """Return ``dist`` without torch's argument checks, for every step.

        ``step_post_hook`` keeps theta in the domain, fit checks the sample
        once, and draws lie in the support, so checking them on every step
        only cost time.
        """
        # Every family takes validate_args, which DistributionFactory omits.
        factory = cast(Callable[..., torch.distributions.Distribution], self.dist)
        return functools.partial(factory, validate_args=False)

    @property
    def _train_dataset(self) -> datasets.TruncatedExponentialDistributionDataset:
        """The training split, which fit sets."""
        loader = _required(self.train_loader_, "train_loader_")
        return cast(datasets.TruncatedExponentialDistributionDataset, loader.dataset)

    def fit(self, S: ch.Tensor):  # pylint: disable=invalid-name
        """Fit the model to the observed (truncated) samples S.

        Without a truncation set, learns one first and fits only the samples
        inside it.

        Args:
            S: Observed samples of shape (num_samples, dims).

        Raises:
            TypeError: If S is not a tensor.
            ValueError: If S has no more samples than dimensions, or the
                batch size exceeds ``num_samples``.
        """
        if not isinstance(S, ch.Tensor):
            raise TypeError(f"S is type: {type(S)}. expected type torch.Tensor.")
        self._check_shape(S)
        self.dims = S.size(1)
        if self.hyperparameters.batch_size > self.hyperparameters.num_samples:
            raise ValueError(
                f"batch size ({self.hyperparameters.batch_size}) must be smaller than "
                f"or equal to the number of samples ({self.hyperparameters.num_samples})."
            )

        self.dist, self.calc_suff_stat = self._build_distribution()
        if self.learns_truncation_set:
            S = self._learn_truncation_set(S)  # pylint: disable=invalid-name
            self._check_shape(S)
        self._set_draws(self.hyperparameters.num_samples)
        self.warm_start_criterion = functools.partial(
            losses.ExponentialFamilyDistributionNLL.apply,
            dims=self.dims,
            dist=self._unvalidated_dist,
        )
        self.warm_start_hessian = self._untruncated_hessian

        self.train_loader_, self.val_loader_ = datasets.make_train_and_val_distr(
            self.hyperparameters,
            S,
            datasets.TruncatedExponentialDistributionDataset,
            {"calc_suff_stat": self.calc_suff_stat},
            self.generator,
        )

        self.n_samples_ = S.size(0)
        self.projection_set, self.radius = None, None
        self.nll_init, self._previous_phase_loss = None, None
        # _calc_emp_model registers a fresh theta, which needs its own hook.
        self._gradient_hook = None
        self._calc_emp_model()
        # The steps skip torch's checks, so the sample is checked here once.
        with ch.no_grad():
            self.dist(self.emp_theta.detach(), self.dims).log_prob(S)
        self.trainer = delphi.trainer.Trainer(self, self.hyperparameters)
        self.procedure = self.trainer.train_model(self.train_loader_, self.val_loader_)
        self._adopt_results(self.procedure)
        return self

    @staticmethod
    def _check_shape(S: ch.Tensor) -> None:  # pylint: disable=invalid-name
        """Raise ValueError unless S has more samples than dimensions."""
        if S.size(0) <= S.size(1):
            raise ValueError(
                "input expected to be shape num samples by dimensions, "
                f"current input is size {S.size()}."
            )

    def _learn_truncation_set(self, S: ch.Tensor) -> ch.Tensor:  # pylint: disable=invalid-name
        """Learn the truncation set, adopt it as phi, and drop samples outside.

        The reference distribution is the untruncated fit to S, the start
        point ``_calc_emp_model`` computes.

        Args:
            S: Observed samples of shape (num_samples, dims).

        Returns:
            The samples inside the learned set.

        Raises:
            ValueError: If the reference's support cannot separate every
                polynomial of ``truncation_set_degree``, as on a small finite
                support.
        """
        degree = self._truncation_set_degree(S.size(1))
        self.train_loader_, self.val_loader_ = datasets.make_train_and_val_distr(
            self.hyperparameters,
            S,
            datasets.TruncatedExponentialDistributionDataset,
            {"calc_suff_stat": self.calc_suff_stat},
            self.generator,
        )
        self._calc_emp_model()
        with ch.no_grad():
            reference = self.dist(self.emp_theta.detach(), self.dims)
        try:
            basis = self._truncation_set_basis(reference, S.size(1), degree)
        except ValueError as e:
            raise ValueError(
                f"{type(self).__name__} cannot learn its truncation set at "
                f"truncation_set_degree={degree}: {e} Lower "
                "the degree, or pass phi."
            ) from e

        reference = _flatten_draws(reference, self.generator)
        unlabeled: Union[ch.Tensor, torch.distributions.Distribution]
        if self.hyperparameters.truncation_set_learner == "constrained":
            unlabeled = reference
            rho = self.hyperparameters.truncation_set_tolerance
            overrides = {
                "reference_samples": self.hyperparameters.truncation_set_num_samples,
            }
        else:
            unlabeled = rng.sample(
                reference,
                (self.hyperparameters.truncation_set_num_samples or S.size(0),),
                self.generator,
            )
            rho = self.hyperparameters.truncation_set_rho
            overrides = None
        self.truncation_set_ = delphi.truncation_set.learn_truncation_set(
            S,
            unlabeled,
            basis,
            learner=self.hyperparameters.truncation_set_learner,
            rho=rho,
            hyperparameters=overrides,
            generator=self.generator,
        )
        self.phi = self.truncation_set_
        # The fit compares the sample's moments with those of E(theta, phi),
        # so a sample the learned set excludes would bias it.
        return S[self.truncation_set_(S).reshape(-1)]

    def _truncation_set_degree(self, width: int) -> int:
        """Return the configured degree, or the default for this width."""
        if self.hyperparameters.truncation_set_degree is not None:
            return self.hyperparameters.truncation_set_degree
        return polynomial.largest_degree(
            width, TRUNCATION_SET_MAX_TERMS, DEFAULT_TRUNCATION_SET_DEGREE
        )

    def _truncation_set_basis(
        self, reference: torch.distributions.Distribution, width: int, degree: int
    ) -> polynomial.Polynomial:
        """Return the polynomial basis the truncation set is learned over.

        Hermite polynomials in the coordinates ``_truncation_set_transform``
        gives, if it gives any; else Laguerre polynomials for a support
        bounded below by zero and Hermite otherwise. Either is then
        orthonormalized under the reference.

        Args:
            reference: The untruncated fit to the sample.
            width: Columns of a sample.
            degree: Total degree of the basis.

        Returns:
            A basis of total degree ``degree``.

        Raises:
            ValueError: If the Gram matrix under the reference is singular.
        """
        transform = self._truncation_set_transform()  # pylint: disable=assignment-from-none
        base: polynomial.Polynomial
        if transform is not None:
            base = transformed.Transformed(
                hermite.Hermite(degree, width, prob=True, norm=True), transform
            )
        elif _nonnegative(reference.support):
            base = laguerre.Laguerre(degree, width, norm=True)
        else:
            base = hermite.Hermite(degree, width, prob=True, norm=True)
        return empirical.EmpiricalOrthonormal(base, reference, generator=self.generator)

    def _truncation_set_transform(
        self,
    ) -> Optional[torch.distributions.transforms.Transform]:
        """Return the coordinates to learn the truncation set in, if not x.

        A heavy-tailed family returns a log, since on its draws the powers
        of x are dominated by a few extreme values.
        """
        return None

    def post_warm_start_hook(self, result: delphi.trainer.RunResult) -> None:
        """Start the procedure from the warm start's estimate; see ``_estimates``."""
        # The config requires record_params_every >= 1, so there are iterates.
        start = _required(self._estimates(result)[1], "the warm start's estimate")
        self.emp_theta = self._constraints(start.detach().clone())
        with ch.no_grad():
            self._write_theta(self.emp_theta)

    def default_projection_set(self) -> sublevel.SublevelSet:
        """Anchor the NLL's sublevel set at the start point, at its first budget."""
        sublevel_set = sublevel.SublevelSet(
            self.emp_theta, self._projection_loss(), self._initial_radius()
        )
        self.nll_init = sublevel_set.level
        return sublevel_set

    def post_phase_hook(
        self, result: delphi.trainer.RunResult
    ) -> tuple[bool, Optional[str]]:
        """Widen the projection budget, or say why the procedure is done.

        With alpha known the budget is log(1 / alpha), whose sublevel set
        holds the truth (Karatapanis et al., 2025), so one phase suffices.
        Without it the budget is a guess, widened by ``rate`` up to
        ``max_radius``. A budget the phase never projected onto constrained
        nothing, so widening it would only rerun the same fit, and widening
        stops once it no longer improves the loss.
        """
        previous = self.radius
        stop, reason = super().post_phase_hook(result)
        if not stop:
            self.logger.info(
                f"widening the projection budget {previous:.4f} -> {self.radius:.4f}"
            )
        return stop, reason

    def _phase_converged(
        self, result: delphi.trainer.RunResult
    ) -> tuple[bool, Optional[str]]:
        """Compare this phase's best loss with the previous phase's."""
        previous, self._previous_phase_loss = (
            self._previous_phase_loss,
            None if result.best_loss is None else float(result.best_loss),
        )
        current = self._previous_phase_loss
        if previous is None or current is None:
            return False, None
        hp = self.hyperparameters
        improvement = previous - current
        if hp.phase_loss_tol is not None and abs(improvement) < hp.phase_loss_tol:
            return True, f"phase_loss_converged ({improvement:.3e})"
        relative = abs(improvement) / (abs(previous) + 1e-10)
        if (
            hp.phase_relative_loss_tol is not None
            and relative < hp.phase_relative_loss_tol
        ):
            return True, f"phase_relative_loss_converged ({relative:.3e})"
        if (
            hp.phase_loss_increase_tol is not None
            and -improvement > hp.phase_loss_increase_tol
        ):
            return True, f"phase_loss_increasing ({-improvement:.3e})"
        return False, None

    def _adopt_results(self, result: delphi.trainer.ProcedureResult) -> None:
        """Take the estimates from the last phase."""
        final = result.final
        self.best_params, self.best_loss = final.best_params, final.best_loss
        self.final_params, self.final_loss = final.final_params, final.final_loss
        self.ema_params, self.avg_params = self._estimates(final)

    def _estimates(
        self, run: delphi.trainer.RunResult
    ) -> tuple[Optional[ch.Tensor], Optional[ch.Tensor]]:
        """Return a run's (ema, avg) iterates; under Newton, both its last.

        Newton's iterates converge rather than hover around the optimum, so
        averaging them only mixes in the earlier, farther ones.
        """
        if self._newton:
            return run.final_params, run.final_params
        return run.ema_params, run.avg_params

    def _build_distribution(self) -> tuple[DistributionFactory, SufficientStatistic]:
        """Return the distribution factory and its sufficient statistic.

        Resolved when ``fit`` runs rather than during ``__init__``, so a
        subclass sets whatever it needs after ``super().__init__`` like any
        other attribute.

        Returns:
            The callable building the distribution from theta, and the
            sufficient statistic of the family.

        Raises:
            NotImplementedError: If the subclass declares no ``family``.
        """
        if self.family is None:
            raise NotImplementedError(
                f"{type(self).__name__} must declare a family class attribute "
                "or override _build_distribution."
            )
        # A family's constructor takes (theta, dims), which its abstract
        # base's signature does not declare.
        factory = cast(DistributionFactory, self.family)
        return factory, self.family.calc_suff_stat

    def hessian(self, theta: Optional[ch.Tensor] = None) -> ch.Tensor:
        """Return the Hessian of the truncated NLL, for deriving step sizes.

        Args:
            theta: Point to evaluate at; defaults to the empirical
                initialization, which is where step sizes are chosen.

        Returns:
            ``Cov[T(z)]`` over the truncated distribution, shaped (k, k).

        Raises:
            errors.SamplingBudgetExceeded: If theta puts almost no mass on
                the truncation set.
        """
        theta = self.emp_theta if theta is None else theta
        with rng.fork(self.generator):
            return losses.TruncatedExponentialFamilyDistributionNLL.hessian(
                theta,
                self.phi,
                self.dims,
                self._unvalidated_dist,
                self.calc_suff_stat,
                self._draws,
            )

    def _set_draws(self, draws: int) -> None:
        """Set the rejection draws behind the criterion and ``hessian``."""
        self._draws = draws
        self.criterion_params = [
            self.phi,
            self.dims,
            self._unvalidated_dist,
            self.calc_suff_stat,
            draws,
            self.hyperparameters.eps,
        ]

    @property
    def _newton(self) -> bool:
        """Whether the run steps by the newton optimizer."""
        return self.hyperparameters.optimizer.lower() == constants.OptimizerType.NEWTON

    def make_optimizer_and_schedule(self, checkpoint=None, warm_start=False):
        """Note which stage the run is, which Newton's draws and stop read."""
        self._warm_starting = warm_start
        return super().make_optimizer_and_schedule(checkpoint, warm_start)

    def _choose_schedule_hessian(
        self, warm_start: bool
    ) -> Optional[Callable[..., ch.Tensor]]:
        """Precondition the phases if configured; return the whitened Hessian.

        With ``precondition`` set, every step of a phase moves by
        ``C^{-1} g`` rather than ``g``, for ``C`` the covariance of ``T(x)``
        over the observed sample, which estimates the truncated NLL's Hessian
        at the truth without sampling. That is plain SGD after the change of
        variables ``theta = L^{-T} psi`` for ``C = L L^T``, so the Fisher
        schedule reads the spectrum of ``L^{-1} H L^{-T}``, near the identity
        where ``C`` is accurate. The warm start is not preconditioned: its
        curvature at a rough start can be far from the optimum's, and a step
        scaled by it left the Wishart's domain at once.
        """
        self._preconditioner = None
        # Newton is affine invariant, so preconditioning would change nothing.
        if warm_start or self._newton or not self.hyperparameters.precondition:
            return super()._choose_schedule_hessian(warm_start)
        factor = ch.linalg.cholesky(self._empirical_hessian())  # pylint: disable=not-callable
        self._preconditioner = ch.cholesky_inverse(factor)
        # A tensor hook rather than step_pre_hook, which runs before
        # optimizer.step's closure recomputes the gradient.
        if self._gradient_hook is None:
            self._gradient_hook = self.theta.register_hook(self._precondition)
        return helpers.whitened_hessian(self.hessian, factor)

    def _empirical_hessian(self) -> ch.Tensor:
        """Return the covariance of ``T(x)`` over the training sample."""
        return ch.atleast_2d(self._train_dataset.S_grad.T.cov())

    def _precondition(self, grad: ch.Tensor) -> ch.Tensor:
        """Return the gradient times the run's preconditioner, if it has one."""
        return grad if self._preconditioner is None else self._preconditioner @ grad

    def _untruncated_hessian(self, theta: Optional[ch.Tensor] = None) -> ch.Tensor:
        """Return the Hessian of the warm-start criterion, as ``hessian`` does."""
        theta = self.emp_theta if theta is None else theta
        return losses.ExponentialFamilyDistributionNLL.hessian(
            theta, self._train_dataset.S, self.dims, self._unvalidated_dist
        )

    def mass_on_set(self, theta: ch.Tensor) -> float:
        """Return the mass theta's distribution puts on the truncation set.

        Plain Monte Carlo rather than the rejection sampler, so a theta with
        almost no mass there returns a small number instead of raising.

        Args:
            theta: Natural parameter to evaluate.

        Returns:
            Estimated probability of the truncation set.
        """
        with ch.no_grad():
            samples = rng.sample(
                self.dist(theta, self.dims), [MASS_DRAWS], self.generator
            )
            phi = _required(self.phi, "phi")
            return float(phi(samples.view(MASS_DRAWS, -1)).float().mean())

    def _initial_radius(self) -> float:
        """Return the NLL budget above the empirical initialization.

        Returns:
            An explicit ``min_radius``, else ``log(1 / alpha)`` when alpha is
            known, else the ``min_radius`` default.
        """
        if "min_radius" in self.hyperparameters.model_fields_set:
            return self.hyperparameters.min_radius
        if self.alpha is not None:
            return math.log(1.0 / self.alpha)
        return self.hyperparameters.min_radius

    @property
    def nll_threshold(self) -> float:
        """NLL budget: non-truncated NLL upper bound for the projection set."""
        return _required(self.nll_init, "nll_init") + _required(self.radius, "radius")

    def _calc_emp_model(self):
        """Initialize theta from the training data.

        Raises:
            NotImplementedError: Always. The empirical mean of ``T(x)`` is the
                mean parameter, and mapping it back to the natural one inverts
                the gradient of the log-partition, which is family-specific.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must override _calc_emp_model to convert "
            "the empirical mean of T(x) to a natural parameter."
        )

    def _compute_nll(self, theta: ch.Tensor) -> float:
        """Compute non-truncated NLL of training samples under theta.

        Args:
            theta: Natural parameters to evaluate.

        Returns:
            Mean negative log-likelihood over training samples.
        """
        with ch.no_grad():
            S = self._train_dataset.S  # pylint: disable=invalid-name
            D = self._unvalidated_dist(theta, self.dims)  # pylint: disable=invalid-name
            return -D.log_prob(S).mean().item()

    def _projection_loss(self) -> Callable[[ch.Tensor], float]:
        """Return ``_compute_nll`` at a cost independent of the sample size.

        The projection bisects on the NLL up to 50 times a step. With
        ``log p(x) = θ·T(x) − A(θ) + log h(x)``, the mean NLL is
        ``A(θ) − θ·mean T(S)`` plus a constant, and ``A(θ)`` is read off the
        log density at one sample. The constant is matched to
        ``_compute_nll`` at ``emp_theta``. A family whose log density is not
        of that form overrides this to return ``_compute_nll``.

        Returns:
            Maps theta to the mean NLL of the training sample.
        """
        dataset = self._train_dataset
        statistic = dataset.S_grad.double()
        mean = statistic.mean(0)
        # The sample nearest the mean statistic keeps both terms small.
        nearest = int((statistic - mean).norm(dim=1).argmin())
        point = dataset.S[nearest : nearest + 1]
        shift = statistic[nearest] - mean

        def loss(theta: ch.Tensor) -> float:
            with ch.no_grad():
                log_prob = self._unvalidated_dist(theta, self.dims).log_prob(point)
                # _compute_nll averages every entry log_prob returns.
                return float(theta.double() @ shift) / log_prob.numel() - float(
                    log_prob.mean()
                )

        offset = self._compute_nll(self.emp_theta) - loss(self.emp_theta)
        return lambda theta: loss(theta) + offset

    def summary(self) -> str:
        """Return a plain-text report on how the fit went.

        Covers the data, the optimization, the estimates, the fitted model's
        own mass on the truncation set and the curvature at the estimate.
        There are no standard errors or p-values: neither analysis this
        follows gives an asymptotic distribution for the estimate.

        Returns:
            The report, ready to print.

        Raises:
            RuntimeError: If called before fit.
        """
        return summary.render(self)

    def forward(self, x):  # pylint: disable=unused-argument
        """Return the current theta parameter (input is unused).

        Args:
            x: Input data (unused).
        """
        return self.theta

    def _constraints(self, theta):
        """Apply parameter constraints. Override in subclasses if needed."""
        return theta

    def _canonical(self, theta: ch.Tensor) -> tuple[ch.Tensor, ...]:
        """Return the canonical estimates theta encodes, one per suffix.

        By default ``family.to_canonical(theta)`` cut into equal parts, one per
        name in ``estimate_suffixes``. A family whose canonical form needs a
        known parameter, or splits unevenly, overrides it.

        Raises:
            NotImplementedError: If the class declares no ``family``.
        """
        family = self.family
        if family is None:
            raise NotImplementedError(
                f"{type(self).__name__} declares no family, so it must override "
                "_canonical."
            )
        return family.to_canonical(theta).chunk(len(self.estimate_suffixes))

    def step_pre_hook(self, optimizer, args, kwargs) -> None:
        """Note the step's start; under Newton, double the draws per step.

        The warm start's criterion is exact, so it draws nothing.
        """
        self._step_start = self.theta.detach().clone()
        if self._newton and not self._warm_starting:
            hp = self.hyperparameters
            self._set_draws(
                min(hp.newton_initial_samples * 2**optimizer.steps, self._max_draws)
            )

    @property
    def _max_draws(self) -> int:
        """The cap on Newton's draws, ``newton_max_samples`` per training row."""
        return math.ceil(
            self.hyperparameters.newton_max_samples * len(self._train_dataset)
        )

    def should_stop(self) -> tuple[bool, Optional[str]]:
        """Under Newton, stop once the decrement is within the noise.

        The squared decrement estimates twice the NLL above the optimum,
        whose statistical scale is ``k / n``; its own sampling noise is
        about ``k / draws``, below which it cannot fall. When the projection
        moved theta, the optimum is on the set's boundary, where the full
        step's decrement stays at the distance to the unconstrained optimum,
        so the step kept is measured instead.
        """
        if not isinstance(self.optimizer, newton.Newton):
            return False, None
        decrement = self.optimizer.decrement
        if decrement is None:
            return False, None
        if self._projected:
            decrement = self.optimizer.decrement_of(
                _required(self._step_start, "the step start") - self.theta.detach()
            )
        k, n = self.theta.numel(), len(self._train_dataset)
        tol = self.hyperparameters.newton_decrement_tol * k / n
        if not self._warm_starting:
            if self._draws < self._max_draws:
                return False, None
            tol = max(tol, 2.0 * k / self._draws)
        if decrement**2 < tol:
            return True, "newton_decrement"
        return False, None

    def step_post_hook(self, optimizer, args, kwargs) -> None:
        """Keep theta in its domain, and optionally on the NLL sublevel set.

        A step that leaves the domain is shortened to half the way to its
        boundary rather than clamped onto it: a parameter at the boundary is
        degenerate, and its draws overflow. With ``project`` set, theta is
        then projected onto ``{θ : L(θ) ≤ nll_threshold}``, per Karatapanis et
        al. (2025), Algorithm 2.
        """
        with ch.no_grad():
            self._write_theta(self._interior_step(self._step_start, self.theta))
            projections = self._projections
            # A warm start runs before the first phase builds the set.
            if self.hyperparameters.project and self.projection_set is not None:
                self._write_theta(self._constraints(self.project(self.theta)))
            self._projected = self._projections > projections

    def _write_theta(self, value: ch.Tensor) -> None:
        """Write a projected theta value back to the parameter storage."""
        self.theta.copy_(value)

    def _in_domain(self, theta: ch.Tensor) -> bool:
        """Return whether ``_constraints`` leaves theta (nearly) unchanged."""
        if not bool(ch.isfinite(theta).all()):
            return False
        moved = float((self._constraints(theta) - theta).abs().max())
        return moved <= 1e-6 * (1.0 + float(theta.abs().max()))

    def _interior_step(self, start: Optional[ch.Tensor], end: ch.Tensor) -> ch.Tensor:
        """Return end, or the point halfway from start to the domain's edge.

        Args:
            start: Theta before the step, inside the domain; None clamps end.
            end: Theta after the step.

        Returns:
            end if it lies in the domain; otherwise the point of the segment
            from start toward end halfway to where it leaves the domain, or
            start itself if end is not finite.
        """
        end = end.detach()
        if self._in_domain(end):
            return end
        if start is None or not self._in_domain(start):
            return self._constraints(end)
        if not bool(ch.isfinite(end).all()):
            return start
        inside, outside = 0.0, 1.0
        for _ in range(_BOUNDARY_BISECTIONS):
            middle = (inside + outside) / 2.0
            if self._in_domain(start + middle * (end - start)):
                inside = middle
            else:
                outside = middle
        return start + (inside / 2.0) * (end - start)

    def __str__(self):
        """Return a human-readable name for this distribution."""
        return "truncated exponential family distribution"


def _estimate_property(estimator: constants.Estimator, index: int) -> property:
    """Return a property reading one canonical estimate of an iterate.

    Args:
        estimator: The iterate, as ``f"{estimator}_params"`` names it.
        index: The estimate's position in ``_canonical``'s result.
    """

    def estimate(self: TruncatedExponentialFamilyDistribution) -> ch.Tensor:
        return self._canonical(getattr(self, f"{estimator}_params"))[index]  # pylint: disable=protected-access

    return property(estimate, doc=f"The {estimator} iterate's canonical estimate.")


def _required(value: Optional[_T], name: str) -> _T:
    """Return value, which fit sets.

    Raises:
        RuntimeError: If value is None, as before fit.
    """
    if value is None:
        raise RuntimeError(f"{name} is set by fit; fit the model first.")
    return value


def _nonnegative(support: Optional[torch.distributions.constraints.Constraint]) -> bool:
    """Return whether a support lies in the nonnegative orthant."""
    while isinstance(support, torch.distributions.constraints.independent):
        support = support.base_constraint
    lower = getattr(support, "lower_bound", None)
    return lower is not None and bool((ch.as_tensor(lower) >= 0.0).all())

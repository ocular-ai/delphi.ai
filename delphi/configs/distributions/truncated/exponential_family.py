# Author: pstefanou12@
"""Configuration models for truncated distribution algorithms."""

from collections.abc import Mapping
from typing import Any, ClassVar, Literal, Optional, Union

import pydantic

from delphi.configs.models import psgd
from delphi.utils import constants


class TruncatedExponentialFamilyDistributionConfig(psgd.PSGDModelConfig):
    """Configuration for truncated exponential family distribution algorithms.

    Attributes:
        eps: Numerical stability constant for the NLL criterion.
        min_radius: Initial NLL budget above the empirical initialization
            for the sublevel-set projection (phase 1).
        max_radius: Maximum NLL budget; the procedure stops when reached.
        rate: Multiplicative expansion factor for geometric phases.
            The automatic schedule expands only when alpha is unknown.
        batch_size: Mini-batch size for training.
        max_draws: Limit on gradient draw growth per training row, rounded
            up, for Newton's adaptive sampling. Sampled Hessians use at
            least twice as many draws as there are parameters, independently
            of this limit.
        num_samples: Monte Carlo samples drawn per NLL evaluation.
        project: Enable per-step sublevel-set projection.
        boundary_bisections: Halvings locating where a step leaves the
            parameter's domain; 30 leaves 2^-30 of the step.
        projection_bisections: Halvings locating the sublevel set's boundary
            when projecting onto it; 50 leaves 2^-50 of the segment.
        phase_loss_tol: Stop widening the budget when a phase improves the
            best loss by less than this; None disables it.
        phase_relative_loss_tol: As phase_loss_tol, relative to the previous
            phase's best loss; None disables it.
        phase_loss_increase_tol: Stop widening the budget when a phase raises
            the best loss by more than this; None disables it.
        precondition: Multiply each phase's gradient by the inverse
            covariance of ``T(x)`` over the sample, for families whose
            sufficient statistics are strongly correlated.
        truncation_set_degree: Total degree of the polynomial threshold the
            truncation set is learned as, when the model has no phi. The
            basis has ``C(degree + dims, dims)`` terms, so when None it is
            the largest degree up to 4 whose basis has at most 250 terms: 4
            up to 6 dims, 3 up to 9, 2 up to 20, and 1 beyond.
        truncation_set_learner: How the set is learned: ``"pu"``, the
            positive-unlabeled reduction (``delphi.truncation_set``), or
            ``"constrained"``, Constrained Regression
            (``delphi.pu_learning.constrained_regression_set``).
        truncation_set_rho: Weight of the reference draws in the
            positive-unlabeled mixture, for ``"pu"``.
        truncation_set_tolerance: Constrained Regression's tolerance rho,
            for ``"constrained"``; the learner's default when None.
        truncation_set_num_samples: Reference draws for the set learner,
            per fit for ``"constrained"``; as many as the sample has when
            None.

    The training defaults are the values the test suite settled on across
    families: 2500 iterations at a learning rate of 1e-2 under the Fisher
    schedule, with 1000 rejection samples per gradient step. A method
    without a learning rate or schedule, such as Newton, ignores them (see
    ``delphi.configs.optimizers``).
    """

    model_config = pydantic.ConfigDict(extra="ignore")

    supported_algorithms: ClassVar[tuple[constants.AlgorithmType, ...]] = (
        constants.AlgorithmType.PROJECTED,
        constants.AlgorithmType.SUBLEVEL,
    )
    default_algorithm: ClassVar[constants.AlgorithmType] = (
        constants.AlgorithmType.SUBLEVEL
    )
    batch_size: int = 10
    tol: float = pydantic.Field(default=1e-1, ge=0.0)
    record_params_every: int = pydantic.Field(default=1, ge=1)
    epochs: Optional[int] = pydantic.Field(default=None, ge=1)
    iterations: Optional[int] = pydantic.Field(default=2500, ge=1)
    optimizer_defaults: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "*": {"lr": 1e-2, "scheduler": {"name": "fisher"}},
        # The NLL is convex, and at the first draws its noise, about
        # num_samples ** -0.5, would reject good steps.
        "newton": {"max_backtracks": 0},
    }
    max_draws: float = pydantic.Field(default=16.0, gt=0.0)

    eps: float = pydantic.Field(default=1e-5, gt=0.0)
    min_radius: float = pydantic.Field(default=3.0, ge=0.0)
    max_radius: float = pydantic.Field(default=10.0, ge=0.0)
    rate: float = pydantic.Field(default=1.1, gt=1.0)
    num_samples: int = pydantic.Field(default=1000, ge=1)
    boundary_bisections: int = pydantic.Field(default=30, ge=1)
    projection_bisections: int = pydantic.Field(default=50, ge=1)
    precondition: bool = False
    truncation_set_degree: Optional[int] = pydantic.Field(default=None, ge=1)
    truncation_set_learner: Literal["pu", "constrained"] = "pu"
    # Lower left the L1 fit at the constant 1 on a halved normal; higher let
    # the reference outweigh the positives inside the set.
    truncation_set_rho: float = pydantic.Field(default=0.4, gt=0.0, lt=1.0)
    truncation_set_tolerance: Optional[float] = pydantic.Field(
        default=None, gt=0.0, lt=1.0
    )
    truncation_set_num_samples: Optional[int] = pydantic.Field(default=None, ge=1)

    @pydantic.field_validator("projection_set", mode="before")
    @classmethod
    def sublevel_projection(cls, value):
        """The built-in projection for these families is the NLL sublevel set."""
        return "default" if isinstance(value, str) and value == "sublevel" else value

    def legacy_phases(
        self, algorithm: constants.AlgorithmType, schedule: Optional[str]
    ) -> Union[psgd.SinglePhaseOptions, psgd.WideningSublevelOptions]:
        """Return the legacy policy; ``psgd`` trains one phase.

        Args:
            algorithm: The legacy algorithm.
            schedule: The legacy projection schedule, or None.

        Returns:
            The equivalent ``phases`` section.

        Raises:
            ValueError: If ``psgd`` is given an expanding schedule.
        """
        if algorithm != constants.AlgorithmType.PROJECTED:
            return super().legacy_phases(algorithm, schedule)
        if schedule not in (None, "fixed", "auto"):
            raise ValueError(
                "Use phases with widening_sublevel for an expanding distribution fit."
            )
        return psgd.SinglePhaseOptions()

    @pydantic.model_validator(mode="after")
    def check_radius(self) -> "TruncatedExponentialFamilyDistributionConfig":
        """Validate that min_radius does not exceed max_radius."""
        if self.min_radius > self.max_radius:
            raise ValueError(
                f"min_radius ({self.min_radius}) must be <= "
                f"max_radius ({self.max_radius})."
            )
        return self

    @pydantic.model_validator(mode="after")
    def resolve_epochs_iterations(
        self,
    ) -> "TruncatedExponentialFamilyDistributionConfig":
        """Clear the default iterations when epochs is explicitly provided.

        The trainer uses exactly one stopping criterion, so a caller choosing
        epochs gets epochs rather than both.
        """
        if (
            "epochs" in self.model_fields_set
            and "iterations" not in self.model_fields_set
        ):
            object.__setattr__(self, "iterations", None)
        return self


class WarmStartedExponentialFamilyDistributionConfig(
    TruncatedExponentialFamilyDistributionConfig
):
    """Configuration for families whose untruncated MLE has no closed form.

    Their rough start is refined to the untruncated MLE first, by a warm
    start of ``warm_start_iterations`` steps.
    """

    warm_start_iterations: Optional[int] = pydantic.Field(
        default=1000, ge=1, serialization_alias="iterations"
    )

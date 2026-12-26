# Author: pstefanou12@
"""Configuration models for truncated distribution algorithms."""

from collections.abc import Mapping
from typing import Any, ClassVar, Literal, Optional

import pydantic

from delphi.configs.algorithms import phases as phases_configs
from delphi.configs.models import projected


class TruncatedExponentialFamilyDistributionConfig(projected.ProjectedModelConfig):
    """Configuration for truncated exponential family distribution algorithms.

    Attributes:
        eps: Numerical stability constant for the NLL criterion.
        min_radius: Initial NLL budget above the empirical initialization
            for the sublevel-set projection (phase 1).
        phases: Widens that budget between phases, at most to its
            ``max_radius``; the automatic schedule widens it only when
            alpha is unknown.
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
        precondition: Multiply each phase's gradient by the inverse
            covariance of ``T(x)`` over the sample, for families whose
            sufficient statistics are strongly correlated.
        truncation_set_degree: Total degree of the polynomial threshold the
            truncation set is learned as, when the model has no phi. The
            basis has ``C(degree + dims, dims)`` terms, so when None it is
            the largest degree up to 4 whose basis has at most 250 terms: 4
            up to 6 dims, 3 up to 9, 2 up to 20, and 1 beyond.
        truncation_set_learner: How the set is learned: ``"pu"``, the
            positive-unlabeled reduction (``delphi.pu_learning.truncation_set``), or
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

    widening_defaults: ClassVar[Mapping[str, Any]] = {"rate": 1.1, "max_radius": 10.0}
    phases: phases_configs.PhasesConfig = pydantic.Field(
        default_factory=phases_configs.WideningSublevelConfig, validate_default=True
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

    @pydantic.model_validator(mode="after")
    def check_radius(self) -> "TruncatedExponentialFamilyDistributionConfig":
        """Validate that min_radius does not exceed the phases' max_radius."""
        limit = getattr(self.phases, "max_radius", None)
        if limit is not None and self.min_radius > limit:
            raise ValueError(
                f"min_radius ({self.min_radius}) must be <= max_radius ({limit})."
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

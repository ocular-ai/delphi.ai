# Author: pstefanou12@
"""Configuration model for the models fit by projected SGD.

A fit with a projection set is one update rule, a projector and a phase
policy. The ``phases`` section selects the policy by ``name``::

    {"phases": {"name": "single"}}
    {"phases": {"name": "widening_sublevel", "schedule": "geometric"}}

The ``algorithm`` and ``projection_schedule`` fields are deprecated spellings
that translate to the same representation.
"""

from collections.abc import Callable
from typing import Annotated, ClassVar, Literal, Optional, Union
import warnings

import pydantic
import torch as ch

from delphi.configs.models import statistical
from delphi.projection_sets import projection_set as projection_set_lib
from delphi.utils import constants


class SinglePhaseOptions(pydantic.BaseModel):
    """Train once, on the problem as configured."""

    model_config = pydantic.ConfigDict(extra="forbid")

    name: Literal[constants.PhasePolicyType.SINGLE] = constants.PhasePolicyType.SINGLE


class WideningSublevelOptions(pydantic.BaseModel):
    """Retrain on a wider set each phase until the best loss settles.

    A field left unset takes the config's field of the same name, with the
    tolerances prefixed ``phase_`` (``loss_tol`` reads ``phase_loss_tol``).
    An explicit None disables a tolerance.

    Attributes:
        schedule: Auto keeps the estimator's rule: one fixed set when its
            radius is known, else geometric. Additive adds one per phase.
        rate: Factor the radius grows by per geometric phase.
        max_radius: Largest radius the phases reach.
        loss_tol: Stop when a phase moves the best loss by at most this.
        relative_loss_tol: As loss_tol, relative to the previous best loss.
        increase_tol: Stop when a phase raises the best loss by more.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    name: Literal[constants.PhasePolicyType.WIDENING_SUBLEVEL] = (
        constants.PhasePolicyType.WIDENING_SUBLEVEL
    )
    schedule: constants.WideningSchedule = constants.WideningSchedule.AUTO
    rate: Optional[float] = pydantic.Field(default=None, gt=1.0)
    max_radius: Optional[float] = pydantic.Field(default=None, ge=0.0)
    loss_tol: Optional[float] = pydantic.Field(default=None, ge=0.0)
    relative_loss_tol: Optional[float] = pydantic.Field(default=None, ge=0.0)
    increase_tol: Optional[float] = pydantic.Field(default=None, ge=0.0)


PhasesOptions = Annotated[
    Union[SinglePhaseOptions, WideningSublevelOptions],
    pydantic.Field(discriminator="name"),
]


class PSGDModelConfig(statistical.StatisticalModelConfig):
    """Base config of the models fit by projected SGD over growing radii.

    Attributes:
        project: Enable the optional parameter projection.
        projection_set: Default set, a fixed set or a tensor transform.
        phases: The phase policy. When omitted it follows ``algorithm`` and
            ``projection_schedule``, else the estimator's default.
        projection_schedule: Deprecated. Fixed selects ``single``; the others
            select ``widening_sublevel`` with that schedule.
        rate: Factor the projection radius grows by per phase when alpha is
            unknown.
        max_radius: Largest radius those phases reach.
        phase_loss_tol: Default ``loss_tol`` of ``widening_sublevel``.
        phase_relative_loss_tol: Default ``relative_loss_tol``.
        phase_loss_increase_tol: Default ``increase_tol``.
    """

    supported_algorithms: ClassVar[tuple[constants.AlgorithmType, ...]] = (
        constants.AlgorithmType.PROJECTED,
    )
    # The algorithm a config without one translates from.
    default_algorithm: ClassVar[constants.AlgorithmType] = (
        constants.AlgorithmType.PROJECTED
    )
    project: bool = True
    projection_set: Union[
        Literal["default", "none"],
        pydantic.InstanceOf[projection_set_lib.ProjectionSet],
        Callable[[ch.Tensor], ch.Tensor],
    ] = "default"
    phases: PhasesOptions = pydantic.Field(default_factory=SinglePhaseOptions)
    projection_schedule: Optional[Literal["auto", "fixed", "additive", "geometric"]] = (
        None
    )
    phase_loss_tol: Optional[float] = pydantic.Field(default=1e-3, ge=0.0)
    phase_relative_loss_tol: Optional[float] = pydantic.Field(default=None, ge=0.0)
    phase_loss_increase_tol: Optional[float] = pydantic.Field(default=None, ge=0.0)
    rate: float = pydantic.Field(default=1.5, gt=1.0)
    max_radius: float = pydantic.Field(default=50.0, gt=0.0)

    def resolve_legacy(self) -> None:
        """Translate ``algorithm`` and ``projection_schedule`` to ``phases``.

        ``gradient_descent`` also turns the projector off. ``psgd`` keeps
        the baseline's widening schedule without phase tolerances, and
        ``progressive_sublevel`` widens with them. The legacy fields are
        cleared, so a copy of the config does not translate twice. A choice
        the caller made counts as set, so converting the config keeps it.

        Raises:
            ValueError: If ``phases`` is set alongside ``projection_schedule``.
        """
        algorithm = self.algorithm or self.default_algorithm
        schedule = self.projection_schedule
        if schedule is not None:
            warnings.warn(
                "projection_schedule is deprecated; use phases.",
                DeprecationWarning,
                stacklevel=2,
            )
            if "phases" in self.model_fields_set:
                raise ValueError("Set phases or projection_schedule, not both.")
        chosen = self.algorithm is not None or schedule is not None
        if algorithm == constants.AlgorithmType.GRADIENT:
            object.__setattr__(self, "project", False)
            self.model_fields_set.add("project")
        if "phases" not in self.model_fields_set:
            phases = self.legacy_phases(algorithm, schedule)
            object.__setattr__(self, "phases", phases)
            if chosen:
                self.model_fields_set.add("phases")
        # The union reads name, which a dump of set fields would leave out.
        self.phases.model_fields_set.add("name")  # pylint: disable=no-member
        object.__setattr__(self, "algorithm", None)
        object.__setattr__(self, "projection_schedule", None)

    def legacy_phases(
        self, algorithm: constants.AlgorithmType, schedule: Optional[str]
    ) -> Union[SinglePhaseOptions, WideningSublevelOptions]:
        """Return the phase policy a legacy algorithm and schedule select.

        Args:
            algorithm: The legacy algorithm.
            schedule: The legacy projection schedule, or None for ``auto``.

        Returns:
            The equivalent ``phases`` section.
        """
        schedule = schedule or "auto"
        if algorithm == constants.AlgorithmType.GRADIENT or schedule == "fixed":
            return SinglePhaseOptions()
        if algorithm == constants.AlgorithmType.PROJECTED:
            return WideningSublevelOptions(
                schedule=schedule,  # type: ignore[arg-type]
                loss_tol=None,
                relative_loss_tol=None,
                increase_tol=None,
            )
        return WideningSublevelOptions(schedule=schedule)  # type: ignore[arg-type]

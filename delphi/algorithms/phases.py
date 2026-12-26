# Author: pstefanou12@
"""Phase policies: what to do between successive runs of one problem.

After each phase the trainer asks the policy whether the phase met a
criterion (``evaluate``), whether another phase can follow (``settled``)
and, if one will, to change the problem (``prepare_next``). ``SinglePhase``
trains once; ``WideningSublevel`` retrains on a wider sublevel set.
"""

import dataclasses
from typing import Optional, Protocol, cast

from delphi import training
from delphi.algorithms import convergence, projector
from delphi.base import errors
from delphi.configs.models import psgd
from delphi.utils import constants

_RELATIVE_FLOOR = 1e-10


class PhasePolicy(Protocol):
    """Decides, after each phase, whether and how to run another."""

    name: str

    def evaluate(self, run: training.RunResult) -> Optional[convergence.Convergence]:
        """Report the criterion the finished phase met, if any.

        Call once per phase, in order.

        Args:
            run: Record of the finished phase.

        Returns:
            The criterion met, whose ``converged`` says whether it certifies
            convergence, or None.
        """

    def settled(self, run: training.RunResult) -> Optional[str]:
        """Say why no further phase can change the problem.

        Args:
            run: Record of the finished phase.

        Returns:
            The reason, or None if ``prepare_next`` can still change it.
        """

    def prepare_next(self) -> None:
        """Change the problem for the next phase."""

    def state_dict(self) -> dict:
        """Return what a resume in a later phase needs."""

    def load_state_dict(
        self, state: dict, previous: Optional[training.RunResult]
    ) -> None:
        """Restore the policy.

        Args:
            state: What ``state_dict`` returned.
            previous: The last finished phase, or None in the first.
        """


class SinglePhase:
    """Train once."""

    name = "SinglePhase"

    def evaluate(self, run: training.RunResult) -> Optional[convergence.Convergence]:
        """Return None: one phase has nothing to compare with."""
        return None

    def settled(self, run: training.RunResult) -> Optional[str]:
        """Return the single-phase reason."""
        return constants.ProcedureStop.SINGLE

    def prepare_next(self) -> None:
        """Leave the problem as it is."""

    def state_dict(self) -> dict:
        """Return nothing: a single phase has no state."""
        return {}

    def load_state_dict(
        self, state: dict, previous: Optional[training.RunResult]
    ) -> None:
        """Restore nothing."""


@dataclasses.dataclass(frozen=True)
class Tolerances:
    """Thresholds on the change in the best loss between phases.

    Attributes:
        absolute: Converged when the change is at most this.
        relative: As absolute, relative to the previous best loss.
        increase: Stopped, unconverged, when the loss rises by more.
    """

    absolute: Optional[float] = None
    relative: Optional[float] = None
    increase: Optional[float] = None


class WideningSublevel:
    """Retrain on a wider set until the best loss settles.

    Attributes:
        name: Policy name for run records.
    """

    name = "WideningSublevel"

    def __init__(  # pylint: disable=too-many-arguments
        self,
        target: projector.Projectable,
        *,
        schedule: str = "auto",
        max_radius: float = 50.0,
        rate: float = 1.5,
        tolerances: Optional[Tolerances] = None,
        builtin: bool = True,
    ):
        """Set the schedule and limits.

        Args:
            target: Model whose ``radius`` is widened.
            schedule: ``additive`` adds one, ``geometric`` multiplies by
                ``rate``; ``auto`` is geometric, and stops after one phase
                when the model's radius is known (``fixed_radius``) or the
                projection never moved a parameter.
            max_radius: Largest radius; reaching it ends the phases.
            rate: Growth factor of geometric phases.
            tolerances: Thresholds on the change in the best loss.
            builtin: Whether the projection is the model's own set. A
                supplied set has a fixed radius.
        """
        self._target = target
        self._schedule = schedule
        self._max_radius = max_radius
        self._rate = rate
        self._tolerances = tolerances or Tolerances()
        self._builtin = builtin
        self._previous: Optional[training.RunResult] = None

    @classmethod
    def from_options(
        cls,
        options: psgd.WideningSublevelOptions,
        hp: psgd.PSGDModelConfig,
        target: projector.Projectable,
    ) -> "WideningSublevel":
        """Build the policy from its config section.

        Args:
            options: The ``phases`` section; unset fields read ``hp``.
            hp: The config holding the defaults.
            target: Model whose radius is widened.

        Returns:
            The policy.
        """
        given = options.model_fields_set
        return cls(
            target,
            schedule=options.schedule,
            max_radius=(
                hp.max_radius if options.max_radius is None else options.max_radius
            ),
            rate=hp.rate if options.rate is None else options.rate,
            tolerances=Tolerances(
                absolute=(
                    options.loss_tol if "loss_tol" in given else hp.phase_loss_tol
                ),
                relative=(
                    options.relative_loss_tol
                    if "relative_loss_tol" in given
                    else hp.phase_relative_loss_tol
                ),
                increase=(
                    options.increase_tol
                    if "increase_tol" in given
                    else hp.phase_loss_increase_tol
                ),
            ),
            builtin=hp.projection_set == "default",
        )

    def _stalled(self, run: training.RunResult) -> Optional[str]:
        """Return why widening cannot help this phase's set, if so."""
        if not run.metrics.get("projection_enabled", False):
            return constants.ProcedureStop.INACTIVE
        if not self._builtin or (
            self._schedule == constants.WideningSchedule.AUTO
            and self._target.fixed_radius
        ):
            return constants.ProcedureStop.FIXED
        if (
            self._schedule == constants.WideningSchedule.AUTO
            and run.metrics["projections"] == 0
        ):
            return constants.ProcedureStop.INACTIVE
        return None

    def evaluate(self, run: training.RunResult) -> Optional[convergence.Convergence]:
        """Compare this phase's best loss with the previous phase's.

        Args:
            run: Record of the finished phase.

        Returns:
            Convergence on the absolute or relative tolerance, a stop that
            is not convergence on a rise past the increase tolerance, or
            None. None too when the set cannot widen, or for the first phase.
        """
        prior, self._previous = self._previous, run
        if (
            prior is None
            or prior.best_loss is None
            or run.best_loss is None
            or self._stalled(run) is not None
        ):
            return None
        previous = float(prior.best_loss)
        improvement = previous - float(run.best_loss)
        relative = abs(improvement) / (abs(previous) + _RELATIVE_FLOOR)
        tol = self._tolerances
        if tol.absolute is not None and abs(improvement) <= tol.absolute:
            return _met(
                constants.ProcedureStop.ABSOLUTE,
                abs(improvement),
                tol.absolute,
                run,
                True,
            )
        if tol.relative is not None and relative <= tol.relative:
            return _met(
                constants.ProcedureStop.RELATIVE, relative, tol.relative, run, True
            )
        if tol.increase is not None and -improvement > tol.increase:
            return _met(
                constants.ProcedureStop.INCREASE,
                -improvement,
                tol.increase,
                run,
                False,
            )
        return None

    def settled(self, run: training.RunResult) -> Optional[str]:
        """Return why the radius cannot widen, or None.

        Args:
            run: Record of the finished phase.

        Returns:
            Fixed or inactive projection, or the radius limit.
        """
        reason = self._stalled(run)
        if reason is not None:
            return reason
        radius = self._target.radius
        if radius is None or radius >= self._max_radius:
            return constants.ProcedureStop.RADIUS_LIMIT
        return None

    def prepare_next(self) -> None:
        """Widen the radius, up to the limit.

        Raises:
            InvalidArgumentValueError: If a geometric schedule cannot widen
                the radius.
        """
        radius = self._target.radius
        if radius is None:
            return
        widened = (
            radius + 1.0
            if self._schedule == constants.WideningSchedule.ADDITIVE
            else radius * self._rate
        )
        if widened <= radius:
            raise errors.InvalidArgumentValueError(
                "A multiplicative projection schedule needs a positive radius."
            )
        self._target.radius = min(widened, self._max_radius)

    def state_dict(self) -> dict:
        """Return the current radius."""
        return {"radius": self._target.radius}

    def load_state_dict(
        self, state: dict, previous: Optional[training.RunResult]
    ) -> None:
        """Restore the radius, and the phase the next is compared with."""
        self._target.radius = state["radius"]
        self._previous = previous


def _met(
    criterion: constants.ProcedureStop,
    value: float,
    tolerance: float,
    run: training.RunResult,
    converged: bool,
) -> convergence.Convergence:
    """Record a phase criterion as a ``Convergence``."""
    return convergence.Convergence(
        converged=converged,
        # StopCriterion lists only per-step tests; the phase tests extend it.
        criterion=cast(convergence.StopCriterion, criterion),
        value=value,
        tolerance=tolerance,
        steps=run.iterations,
    )


def from_config(hp: object, target: object) -> PhasePolicy:
    """Build the policy a config selects.

    Args:
        hp: Resolved config. One without a widening section selects
            ``SinglePhase``.
        target: The model. One with a ``make_phase_policy`` method builds
            its own, such as a search that is its problem. A widening
            section needs it to expose a radius; a model that does not has
            nothing to widen and trains once.

    Returns:
        A new policy, holding the state of one procedure.
    """
    factory = getattr(target, "make_phase_policy", None)
    if callable(factory):
        return factory()
    options = getattr(hp, "phases", None)
    if not isinstance(options, psgd.WideningSublevelOptions):
        return SinglePhase()
    if not isinstance(target, projector.Projectable) or not isinstance(
        hp, psgd.PSGDModelConfig
    ):
        return SinglePhase()
    return WideningSublevel.from_options(options, hp, target)

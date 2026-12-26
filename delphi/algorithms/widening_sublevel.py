# Author: pstefanou12@
"""The phase policy that widens a projection set between phases.

Used when the truncation set's mass is unknown, so no fixed radius is known
to hold the optimum: each phase retrains on a wider set until the best loss
settles.
"""

from typing import Optional

from delphi import training
from delphi.algorithms import convergence, phases, projector
from delphi.base import errors
from delphi.configs.algorithms import phases as phases_configs
from delphi.configs.models import projected
from delphi.utils import constants

_RELATIVE_FLOOR = 1e-10


class WideningSublevel(phases.PhasePolicy):
    """Retrain on a wider set until the best loss settles."""

    name = "WideningSublevel"

    def __init__(
        self,
        target: projector.Projectable,
        config: phases_configs.WideningSublevelConfig,
        *,
        builtin: bool = True,
    ):
        """Bind the policy to the model whose ``radius`` it widens.

        Args:
            target: Model whose ``radius`` is widened.
            config: The schedule, its limit and the tolerances. The ``auto``
                schedule is geometric, and stops after one phase when the
                model's radius is known (``fixed_radius``) or the projection
                never moved a parameter.
            builtin: Whether the projection is the model's own set. A
                supplied set has a fixed radius.
        """
        self._target: projector.Projectable = target
        self._config: phases_configs.WideningSublevelConfig = config
        self._builtin: bool = builtin
        self._previous: Optional[training.RunResult] = None

    def _stalled(self, run: training.RunResult) -> Optional[str]:
        """Return why widening cannot help this phase's set, if so."""
        if not run.metrics.get("projection_enabled", False):
            return constants.ProcedureStop.INACTIVE
        if not self._builtin or (
            self._config.schedule == constants.WideningSchedule.AUTO
            and self._target.fixed_radius
        ):
            return constants.ProcedureStop.FIXED
        if (
            self._config.schedule == constants.WideningSchedule.AUTO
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
        tol = self._config
        if tol.loss_tol is not None and abs(improvement) <= tol.loss_tol:
            return _met(
                constants.ProcedureStop.ABSOLUTE,
                abs(improvement),
                tol.loss_tol,
                run,
                True,
            )
        if tol.relative_loss_tol is not None and relative <= tol.relative_loss_tol:
            return _met(
                constants.ProcedureStop.RELATIVE,
                relative,
                tol.relative_loss_tol,
                run,
                True,
            )
        if tol.increase_tol is not None and -improvement > tol.increase_tol:
            return _met(
                constants.ProcedureStop.INCREASE,
                -improvement,
                tol.increase_tol,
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
        if radius is None or radius >= self._config.max_radius:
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
            if self._config.schedule == constants.WideningSchedule.ADDITIVE
            else radius * self._config.rate
        )
        if widened <= radius:
            raise errors.InvalidArgumentValueError(
                "A multiplicative projection schedule needs a positive radius."
            )
        self._target.radius = min(widened, self._config.max_radius)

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
        criterion=criterion,
        value=value,
        tolerance=tolerance,
        steps=run.iterations,
    )


def select(
    hp: projected.ProjectedModelConfig, target: projector.Projectable
) -> phases.PhasePolicy:
    """Return the policy a projected model's ``phases`` section names.

    Args:
        hp: The model's validated config.
        target: The model.

    Returns:
        A new policy, holding the state of one procedure.
    """
    if isinstance(hp.phases, phases_configs.SinglePhaseConfig):
        return phases.SinglePhase()
    return WideningSublevel(
        target, hp.phases, builtin=isinstance(hp.projection_set, str)
    )

# Author: pstefanou12@
"""Projected updates and optional radius expansion across phases."""

from collections.abc import Callable
from typing import Optional, Protocol, runtime_checkable

import torch as ch

from delphi.algorithms.gradient_descent import GradientDescent
from delphi.base.errors import InvalidArgumentTypeError, InvalidArgumentValueError
from delphi.configs.models import psgd
import delphi.delphi
from delphi.projection_sets.projection_set import ProjectionSet
import delphi.training
from delphi.utils import constants


@runtime_checkable
class Projectable(Protocol):
    """The operations a model supplies to support constrained updates."""

    project_initial: bool
    fixed_radius: bool
    radius: Optional[float]
    projection_set: Optional[ProjectionSet]

    def default_projection_set(self) -> ProjectionSet:
        """Build the first feasible set from the training sample."""

    def project_parameters(self, project: Callable[[ch.Tensor], ch.Tensor]) -> None:
        """Apply the projection in the model's parameterization."""


class PSGD(GradientDescent):
    """Projected SGD, sharing the projection step with other optimizers.

    The model supplies the feasible set and knows how to read and write
    its parameters. User-supplied projectors have fixed geometry.
    """

    hp: psgd.PSGDModelConfig

    def __init__(self, stage: delphi.training.Stage, model: delphi.delphi.DelphiModel):
        """Bind the projection for the current stage.

        Args:
            stage: Settings, including the selected projector and schedule.
            model: A model exposing its native projection operations.

        Raises:
            InvalidArgumentTypeError: If the model cannot project its parameters.
        """
        if not isinstance(stage.config, psgd.PSGDModelConfig):
            raise InvalidArgumentTypeError("Projected updates require PSGDModelConfig.")
        if not isinstance(model, Projectable):
            raise InvalidArgumentTypeError(
                "Projected updates require a projectable model."
            )
        self._target: Projectable = model
        self._project: Optional[Callable[[ch.Tensor], ch.Tensor]] = None
        self._projections = 0
        self._distance = 0.0
        selected = model.projection_set
        first = selected is None
        choice = stage.config.projection_set
        self._builtin = choice == "default"
        if not stage.warm_start and stage.config.project and choice != "none":
            if choice == "default":
                if selected is None:
                    selected = model.default_projection_set()
                    model.radius = selected.radius
                else:
                    selected.radius = model.radius
                model.projection_set = selected
                self._project = selected.project
            elif isinstance(choice, ProjectionSet):
                model.projection_set = choice
                model.radius = choice.radius
                self._project = choice.project
            else:
                self._project = choice
        if first and self._project is not None and model.project_initial:
            with ch.no_grad():
                model.project_parameters(self._checked_projection)

        super().__init__(stage, model)
        # The model restores its mathematical domain first. Optimizer hooks
        # run once per actual step, including direct calls to optimizer.step.
        if not stage.warm_start and self._project is not None:
            self.optimizer.register_step_post_hook(self._after_update)

    @ch.no_grad()
    def _after_update(
        self, _optimizer: ch.optim.Optimizer, _args: tuple, _kwargs: dict
    ) -> None:
        self._target.project_parameters(self.project)

    def _checked_projection(self, value: ch.Tensor) -> ch.Tensor:
        """Isolate user code from parameter storage and check its result."""
        if self._project is None:
            raise InvalidArgumentValueError("No projection is enabled for this stage.")
        if self._builtin:
            return self._project(value)
        projected = self._project(value.detach().clone())
        if not isinstance(projected, ch.Tensor):
            raise InvalidArgumentTypeError("Projection must return a tensor.")
        if (
            projected.shape != value.shape
            or projected.dtype != value.dtype
            or projected.device != value.device
            or not ch.isfinite(projected).all()
        ):
            raise InvalidArgumentValueError(
                "Projection must preserve shape, dtype and device and return finite values."
            )
        return projected

    def project(self, value: ch.Tensor) -> ch.Tensor:
        """Project a value and count actual movement.

        Args:
            value: Joint parameter tensor in the model's coordinates.

        Returns:
            A finite tensor with the same shape, dtype and device.

        Raises:
            InvalidArgumentValueError: For a missing or incompatible projection.
            InvalidArgumentTypeError: If the projector returns a non-tensor.
        """
        projected = self._checked_projection(value)
        if projected is not value:
            distance = float((projected - value.detach()).norm())
            if distance > 0:
                self._projections += 1
                self._distance += distance
        return projected

    def post_phase_hook(
        self, result: delphi.training.RunResult
    ) -> tuple[bool, Optional[str]]:
        if self._project is None:
            return True, constants.ProcedureStop.INACTIVE
        if (
            self.hp.projection_set != "default"
            or self.hp.projection_schedule == "fixed"
            or (self.hp.projection_schedule == "auto" and self._target.fixed_radius)
        ):
            return True, constants.ProcedureStop.FIXED
        if self.hp.projection_schedule == "auto" and result.metrics["projections"] == 0:
            return True, constants.ProcedureStop.INACTIVE
        stop, reason = self._phase_converged(result)
        if stop:
            return stop, reason
        radius = self._target.radius
        if radius is None or radius >= self.hp.max_radius:
            return True, constants.ProcedureStop.RADIUS_LIMIT
        widened = (
            radius + 1.0
            if self.hp.projection_schedule == "additive"
            else radius * self.hp.rate
        )
        if widened <= radius:
            raise InvalidArgumentValueError(
                "A multiplicative projection schedule needs a positive radius."
            )
        self._target.radius = min(widened, self.hp.max_radius)
        return False, None

    def _phase_converged(
        self, result: delphi.training.RunResult
    ) -> tuple[bool, Optional[str]]:
        """Check for convergence before widening the set."""
        return False, None

    def converged(
        self, result: delphi.training.RunResult, reason: Optional[str]
    ) -> bool:
        if reason == constants.ProcedureStop.RADIUS_LIMIT:
            return False
        return super().converged(result, reason)

    def state_dict(self) -> dict:
        return {
            **super().state_dict(),
            "projections": self._projections,
            "distance": self._distance,
        }

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self._projections = state.get("projections", 0)
        self._distance = state.get("distance", 0.0)

    def run_metrics(self) -> dict:
        return {
            **super().run_metrics(),
            "radius": self._target.radius,
            "projection_enabled": self._project is not None,
            "projections": self._projections,
            "projection_distance": self._distance,
        }

# Author: pstefanou12@
"""Projected updates and optional radius expansion across phases."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Optional, Protocol, cast

import torch as ch

from delphi.algorithms.gradient_descent import GradientDescent
from delphi.base import errors
from delphi.projection_sets.projection_set import ProjectionSet

if TYPE_CHECKING:
    import delphi.trainer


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

    _project: Optional[Callable[[ch.Tensor], ch.Tensor]] = None
    _projections = 0
    _distance = 0.0

    @property
    def _target(self) -> Projectable:
        return cast(Projectable, self.model)

    def pre_phase_hook(self) -> None:
        self._projections, self._distance = 0, 0.0
        model = self._target
        hp = self.model.hyperparameters
        self._project = None
        selected = model.projection_set
        first = selected is None
        choice = hp.projection_set
        if hp.project and choice != "none":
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
        super().pre_phase_hook()
        if first and self._project is not None and model.project_initial:
            with ch.no_grad():
                model.project_parameters(self._checked_projection)

    def setup(self, stage: "delphi.trainer.Stage", checkpoint: Optional[dict]) -> None:
        super().setup(stage, checkpoint)
        # The model restores its mathematical domain first. Optimizer hooks
        # run once per actual step, including direct calls to optimizer.step.
        if not stage.warm_start and self._project is not None:
            self.model.required_optimizer.register_step_post_hook(self._after_update)

    @ch.no_grad()
    def _after_update(self, optimizer, args, kwargs) -> None:
        del optimizer, args, kwargs
        self._target.project_parameters(self.project)

    def _checked_projection(self, value: ch.Tensor) -> ch.Tensor:
        """Isolate user code from parameter storage and check its result."""
        assert self._project is not None
        if self.model.hyperparameters.projection_set == "default":
            return self._project(value)
        projected = self._project(value.detach().clone())
        if not isinstance(projected, ch.Tensor):
            raise errors.InvalidArgumentTypeError("Projection must return a tensor.")
        if (
            projected.shape != value.shape
            or projected.dtype != value.dtype
            or projected.device != value.device
            or not ch.isfinite(projected).all()
        ):
            raise errors.InvalidArgumentValueError(
                "Projection must preserve shape, dtype and device and return finite values."
            )
        return projected

    def project(self, value: ch.Tensor) -> ch.Tensor:
        """Count actual movement, including for callables that return copies."""
        projected = self._checked_projection(value)
        if projected is not value:
            distance = float((projected - value.detach()).norm())
            if distance > 0:
                self._projections += 1
                self._distance += distance
        return projected

    def post_phase_hook(
        self, result: "delphi.trainer.RunResult"
    ) -> tuple[bool, Optional[str]]:
        model = self._target
        hp = self.model.hyperparameters
        if self._project is None:
            return True, "radius_not_binding"
        if (
            hp.projection_set != "default"
            or hp.projection_schedule == "fixed"
            or (hp.projection_schedule == "auto" and model.fixed_radius)
        ):
            return True, "fixed_radius"
        if hp.projection_schedule == "auto" and result.metrics["projections"] == 0:
            return True, "radius_not_binding"
        stop, reason = self._phase_converged(result)
        if stop:
            return stop, reason
        radius = model.radius
        if radius is None or radius >= hp.max_radius:
            return True, "max_radius"
        widened = (
            radius + 1.0 if hp.projection_schedule == "additive" else radius * hp.rate
        )
        if widened <= radius:
            raise errors.InvalidArgumentValueError(
                "A multiplicative projection schedule needs a positive radius."
            )
        model.radius = min(widened, hp.max_radius)
        return False, None

    def _phase_converged(
        self, result: "delphi.trainer.RunResult"
    ) -> tuple[bool, Optional[str]]:
        """Check for convergence before widening the set."""
        return False, None

    def converged(
        self, result: "delphi.trainer.RunResult", reason: Optional[str]
    ) -> bool:
        if reason == "max_radius":
            return False
        return super().converged(result, reason)

    def run_metrics(self) -> dict:
        return {
            **super().run_metrics(),
            "radius": self._target.radius,
            "projections": self._projections,
            "projection_distance": self._distance,
        }

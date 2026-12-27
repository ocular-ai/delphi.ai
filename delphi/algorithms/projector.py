# Author: pstefanou12@
"""Optional projection of the parameters after each committed update.

A ``Projector`` holds the feasible set and counts how far it moves the
parameters. The model restores its mathematical domain first; the projector
is an optimizer step post-hook registered after that.
"""

from collections.abc import Callable
from typing import Optional, Protocol, runtime_checkable

import torch as ch
from torch import optim

from delphi import delphi, training
from delphi.base import errors
from delphi.configs.models import projected
from delphi.projection_sets import projection_set

# Projectable has a field named after the module.
_ProjectionSet = projection_set.ProjectionSet


@runtime_checkable
class Projectable(Protocol):
    """The operations a model supplies to support constrained updates."""

    project_initial: bool
    fixed_radius: bool
    radius: Optional[float]
    projection_set: Optional[_ProjectionSet]

    def default_projection_set(self) -> _ProjectionSet:
        """Build the first feasible set from the training sample."""

    def project_parameters(self, project: Callable[[ch.Tensor], ch.Tensor]) -> None:
        """Apply the projection in the model's parameterization."""

    def post_projection_hook(self, optimizer: optim.Optimizer) -> None:
        """Respond to a projection that moved the parameters."""


class Projector:
    """Project the parameters onto a set and count the movement.

    Attributes:
        name: ``Projector`` and the set's class, for run records.
    """

    def __init__(
        self,
        target: Projectable,
        project: Callable[[ch.Tensor], ch.Tensor],
        *,
        builtin: bool,
        name: str,
        initial: bool,
    ):
        """Bind a projection to the model whose parameters it constrains.

        Args:
            target: Model exposing its parameters and radius.
            project: Maps the joint parameter tensor onto the set.
            builtin: Whether ``project`` is the model's own set, which needs
                no isolation or output check.
            name: Name for run records.
            initial: Whether to project the starting point before training.
        """
        self.name: str = name
        self._target: Projectable = target
        self._project: Callable[[ch.Tensor], ch.Tensor] = project
        self._builtin: bool = builtin
        self._initial: bool = initial
        self._projections: int = 0
        self._distance: float = 0.0

    @classmethod
    def select(
        cls, stage: training.Stage, model: delphi.DelphiModel
    ) -> Optional["Projector"]:
        """Resolve the stage's projection, or None when none applies.

        A warm start never projects. ``projection_set`` is the model's
        default set, a supplied set or a callable.

        Args:
            stage: Settings, including ``project`` and ``projection_set``.
            model: The model to constrain.

        Returns:
            The projector, or None for a warm start, ``project=False``,
            ``projection_set="none"`` or a config without projection.

        Raises:
            InvalidArgumentTypeError: If the model cannot project.
        """
        hp = stage.config
        if not isinstance(hp, projected.ProjectedModelConfig):
            return None
        choice = hp.projection_set
        if stage.warm_start or not hp.project or choice == "none":
            return None
        if not isinstance(model, Projectable):
            raise errors.InvalidArgumentTypeError(
                "Projected updates require a projectable model."
            )
        selected = model.projection_set
        first = selected is None
        project: Callable[[ch.Tensor], ch.Tensor]
        if isinstance(choice, str):
            if selected is None:
                selected = model.default_projection_set()
            # A resumed phase sets the radius before the set exists.
            if model.radius is None:
                model.radius = selected.radius
            selected.radius = model.radius
            model.projection_set = selected
            project, shown = selected.project, type(selected).__name__
        elif isinstance(choice, projection_set.ProjectionSet):
            model.projection_set = choice
            model.radius = choice.radius
            project, shown = choice.project, type(choice).__name__
        else:
            project, shown = choice, "callable"
        return cls(
            model,
            project,
            builtin=isinstance(choice, str),
            name=f"Projector({shown})",
            initial=first and model.project_initial,
        )

    def start(self) -> None:
        """Project the starting point, for a model that asks for it."""
        if self._initial:
            with ch.no_grad():
                self._target.project_parameters(self._checked)

    def attach(self, optimizer: optim.Optimizer) -> ch.utils.hooks.RemovableHandle:
        """Project after every step the optimizer takes.

        Args:
            optimizer: The stage's optimizer.

        Returns:
            The hook handle.
        """
        return optimizer.register_step_post_hook(self._after_update)

    @ch.no_grad()
    def _after_update(
        self, optimizer: optim.Optimizer, _args: tuple, _kwargs: dict
    ) -> None:
        before = self._projections
        self._target.project_parameters(self.project)
        if self._projections == before:
            return
        measure = getattr(optimizer, "measure_kept_step", None)
        if measure is not None:
            measure()
        self._target.post_projection_hook(optimizer)

    def _checked(self, value: ch.Tensor) -> ch.Tensor:
        """Isolate user code from parameter storage and check its result."""
        if self._builtin:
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
                "Projection must preserve shape, dtype and device and return "
                "finite values."
            )
        return projected

    def project(self, value: ch.Tensor) -> ch.Tensor:
        """Project a value and count actual movement.

        Args:
            value: Joint parameter tensor in the model's coordinates.

        Returns:
            A finite tensor with the same shape, dtype and device.

        Raises:
            InvalidArgumentValueError: For an incompatible projection.
            InvalidArgumentTypeError: If the projector returns a non-tensor.
        """
        projected = self._checked(value)
        if projected is not value:
            distance = float((projected - value.detach()).norm())
            if distance > 0:
                self._projections += 1
                self._distance += distance
        return projected

    def state_dict(self) -> dict:
        """Return the projection counts a resumed run continues from."""
        return {"projections": self._projections, "distance": self._distance}

    def load_state_dict(self, state: dict) -> None:
        """Restore the projection counts saved by ``state_dict``."""
        self._projections = state.get("projections", 0)
        self._distance = state.get("distance", 0.0)

    def metrics(self) -> dict:
        """Return the counts and radius of the run so far."""
        return {
            "radius": self._target.radius,
            "projection_enabled": True,
            "projections": self._projections,
            "projection_distance": self._distance,
        }

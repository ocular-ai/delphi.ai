# Author: pstefanou12@
"""Observe a fit with plain functions or objects, without a base class.

A callback is a function ``fn(trainer, model, event)``. Pass them to a fit
as a mapping from event name to functions, or as objects with some
``on_*`` methods::

    estimator.fit(data, callbacks={"on_update": [record]})
    estimator.fit(data, callbacks=[Recorder()])

Built-ins are named in the config, so the run config records them::

    {"callbacks": ["progress", {"name": "store", "path": "runs/a"}]}

Callbacks only observe: they must not change parameters, optimizer state,
data or random state. One that raises aborts the fit.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
from typing import TYPE_CHECKING, Any, Optional, Protocol, Union

from cox.store import Store
from tqdm import tqdm

from delphi.base import errors
from delphi.utils import constants, helpers

if TYPE_CHECKING:
    from delphi import training

EVENTS: tuple[str, ...] = (
    "on_fit_start",
    "on_phase_start",
    "on_epoch_start",
    "on_update",
    "on_validation_start",
    "on_validation_end",
    "on_epoch_end",
    "on_phase_end",
    "on_fit_end",
    "on_exception",
)

CallbackFunction = Callable[[Any, Any, Any], None]
Handlers = dict[str, list[CallbackFunction]]
Callbacks = Union[
    Mapping[str, Union[CallbackFunction, Sequence[CallbackFunction]]],
    Sequence[object],
]


@dataclasses.dataclass(frozen=True)
class FitStartEvent:
    """The fit is about to begin.

    Attributes:
        config: The resolved settings of the main phases.
    """

    config: Any


@dataclasses.dataclass(frozen=True)
class PhaseStartEvent:
    """A warm start or phase is about to begin.

    Attributes:
        stage: The stage, whose ``warm_start`` flag marks the warm start.
    """

    stage: training.Stage


@dataclasses.dataclass(frozen=True)
class EpochStartEvent:
    """A training epoch is about to begin.

    Attributes:
        epoch: The 1-based epoch within the current phase.
        iteration: Batches taken so far in the phase.
    """

    epoch: int
    iteration: int


@dataclasses.dataclass(frozen=True)
class UpdateEvent:
    """One committed update, after projection and domain handling.

    Attributes:
        role: The optimizer's role; ``"main"`` for a single optimizer, the
            counted name for a solver without one.
        index: The 1-based count of this role's updates in the phase.
        iteration: The 1-based training batch the update belongs to.
        metrics: The model's scalar metrics for the step.
    """

    role: str
    index: int
    iteration: int
    metrics: Mapping[str, float]


@dataclasses.dataclass(frozen=True)
class ValidationStartEvent:
    """An interval validation pass is about to run.

    Attributes:
        epoch: The current epoch.
        iteration: Batches taken so far in the phase.
    """

    epoch: int
    iteration: int


@dataclasses.dataclass(frozen=True)
class ValidationEndEvent:
    """An interval validation pass finished.

    Attributes:
        epoch: The current epoch.
        iteration: Batches taken so far in the phase.
        loss: The pass's mean loss, or None if it recorded none.
        metrics: The pass's epoch-averaged model metrics.
    """

    epoch: int
    iteration: int
    loss: Optional[float]
    metrics: Mapping[str, float]


@dataclasses.dataclass(frozen=True)
class EpochEndEvent:  # pylint: disable=too-many-instance-attributes
    """A training epoch and its end-of-epoch validation finished.

    Attributes:
        epoch: The epoch just finished.
        iteration: Batches taken so far in the phase.
        train_loss: The epoch's mean training loss, or None.
        val_loss: The end-of-epoch validation loss, or None.
        train_metrics: The epoch-averaged training metrics.
        val_metrics: The epoch-averaged validation metrics.
    """

    epoch: int
    iteration: int
    train_loss: Optional[float]
    val_loss: Optional[float]
    train_metrics: Mapping[str, float]
    val_metrics: Mapping[str, float]


@dataclasses.dataclass(frozen=True)
class ExceptionEvent:
    """The fit failed.

    Attributes:
        error: The original exception, which propagates after dispatch.
    """

    error: BaseException


class Callback(Protocol):
    """Typing aid: an object implementing any of these methods is a callback.

    No subclassing is required, and no method is mandatory. ``on_phase_end``
    receives a ``RunResult`` and ``on_fit_end`` a ``ProcedureResult``.
    """

    def on_fit_start(self, trainer, model, event: FitStartEvent) -> None: ...
    def on_phase_start(self, trainer, model, event: PhaseStartEvent) -> None: ...
    def on_epoch_start(self, trainer, model, event: EpochStartEvent) -> None: ...
    def on_update(self, trainer, model, event: UpdateEvent) -> None: ...
    def on_validation_start(
        self, trainer, model, event: ValidationStartEvent
    ) -> None: ...
    def on_validation_end(self, trainer, model, event: ValidationEndEvent) -> None: ...
    def on_epoch_end(self, trainer, model, event: EpochEndEvent) -> None: ...
    def on_phase_end(self, trainer, model, event: training.RunResult) -> None: ...
    def on_fit_end(self, trainer, model, event: training.ProcedureResult) -> None: ...
    def on_exception(self, trainer, model, event: ExceptionEvent) -> None: ...


def _check_event(name: str) -> None:
    if name not in EVENTS:
        raise errors.InvalidArgumentValueError(
            f"unknown callback event {name!r}; events are {', '.join(EVENTS)}."
        )


def add_callbacks(handlers: Handlers, callbacks: Optional[Callbacks]) -> None:
    """Append callbacks to handlers, in registration order.

    Args:
        handlers: Functions by event name, extended in place.
        callbacks: A mapping from event name to a function or a list of
            functions, or a sequence of objects with some ``on_*`` methods.

    Raises:
        InvalidArgumentValueError: For an unknown event name, or an object
            without any event method.
        InvalidArgumentTypeError: For anything not callable.
    """
    if callbacks is None:
        return
    if isinstance(callbacks, Mapping):
        for name, functions in callbacks.items():
            _check_event(name)
            if callable(functions):
                functions = [functions]
            for function in functions:
                if not callable(function):
                    raise errors.InvalidArgumentTypeError(
                        f"callback for {name} must be callable; got {function!r}."
                    )
                handlers.setdefault(name, []).append(function)
        return
    if isinstance(callbacks, (str, bytes)) or not isinstance(callbacks, Sequence):
        raise errors.InvalidArgumentTypeError(
            "callbacks must be a mapping or a sequence of objects."
        )
    for callback in callbacks:
        names = [name for name in dir(callback) if name.startswith("on_")]
        if not names:
            raise errors.InvalidArgumentValueError(
                f"{callback!r} has no on_* event method."
            )
        for name in names:
            _check_event(name)
            method = getattr(callback, name)
            if not callable(method):
                raise errors.InvalidArgumentTypeError(
                    f"{type(callback).__name__}.{name} must be callable."
                )
            handlers.setdefault(name, []).append(method)


class ProgressCallback:
    """Show a tqdm bar of updates for each training epoch."""

    def __init__(self) -> None:
        """Start without a bar."""
        self._bar: Optional[tqdm] = None
        self._loss: helpers.AverageMeter = helpers.AverageMeter()
        self._seen: int = 0

    def on_epoch_start(self, trainer, model, event: EpochStartEvent) -> None:
        """Open the epoch's bar."""
        del model, event
        self._close()
        self._loss = helpers.AverageMeter()
        self._seen = len(trainer.train_losses)
        self._bar = tqdm(total=trainer.num_batches, leave=False)

    def on_update(self, trainer, model, event: UpdateEvent) -> None:
        """Advance the bar and describe the epoch so far."""
        if self._bar is None:
            return
        # The step's loss reaches train_losses only once the step returns.
        for loss in trainer.train_losses[self._seen :]:
            self._loss.update(loss.item())
        self._seen = len(trainer.train_losses)
        self._bar.update(1)
        if self._loss.count:
            self._bar.set_description(
                model.description(
                    constants.ProcedureStage.TRAIN,
                    trainer.epoch,
                    event.iteration,
                    self._loss,
                )
            )

    def on_epoch_end(self, trainer, model, event: EpochEndEvent) -> None:
        """Close the epoch's bar."""
        del trainer, model, event
        self._close()

    def on_exception(self, trainer, model, event: ExceptionEvent) -> None:
        """Close the bar of a failed epoch."""
        del trainer, model, event
        self._close()

    def _close(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None


class StoreCallback:
    """Log the config and each epoch's losses and metrics to a cox store.

    The logs table is created at the first epoch, so its schema includes the
    model's metric columns.
    """

    def __init__(
        self,
        path: Optional[str] = None,
        *,
        store: Optional[Store] = None,
        exp_id: Optional[str] = None,
    ) -> None:
        """Bind a store.

        Args:
            path: Directory of a new cox store; used when ``store`` is None.
            store: An open store.
            exp_id: Experiment id of the new store.

        Raises:
            InvalidArgumentValueError: If neither a path nor a store is given.
        """
        self._owned: bool = store is None
        if store is None:
            if path is None:
                raise errors.InvalidArgumentValueError("store needs a path or a store.")
            store = Store(path, exp_id=exp_id)
        self.store: Store = store
        self._logs_ready: bool = False

    def on_fit_start(self, trainer, model, event: FitStartEvent) -> None:
        """Record the config in the metadata table."""
        del trainer, model
        helpers.setup_store_with_metadata(_Metadata(event.config), self.store)

    def on_fit_end(self, trainer, model, event) -> None:
        """Close a store this callback opened."""
        del trainer, model, event
        self._close()

    def on_exception(self, trainer, model, event: ExceptionEvent) -> None:
        """Close a store this callback opened."""
        del trainer, model, event
        self._close()

    def _close(self) -> None:
        if self._owned:
            self.store.close()
            self._owned = False

    def on_epoch_end(self, trainer, model, event: EpochEndEvent) -> None:
        """Append the epoch's row to the logs table."""
        del model
        if not self._logs_ready:
            schema = {
                "epoch": int,
                "train_loss": float,
                "val_loss": float,
                "time": float,
            }
            schema.update({f"train_{k}": float for k in event.train_metrics})
            schema.update({f"val_{k}": float for k in event.val_metrics})
            self.store.add_table(constants.LOGS_TABLE, schema)
            self._logs_ready = True
        row: dict = {
            "epoch": event.epoch,
            "train_loss": event.train_loss,
            "val_loss": event.val_loss,
            "time": trainer.seconds_elapsed(),
        }
        row.update({f"train_{k}": float(v) for k, v in event.train_metrics.items()})
        row.update({f"val_{k}": float(v) for k, v in event.val_metrics.items()})
        self.store[constants.LOGS_TABLE].append_row(row)


class _Metadata:
    """A config's scalar fields, as ``helpers.setup_store_with_metadata`` reads."""

    def __init__(self, config) -> None:
        self._config = config

    def as_dict(self) -> dict:
        """Return the config with non-scalar values rendered as strings."""
        values = self._config.model_dump(mode="json", fallback=str)
        return {
            name: value
            if isinstance(value, (bool, int, float, str)) or value is None
            else str(value)
            for name, value in values.items()
        }


BUILTINS: dict[str, Callable[..., object]] = {
    "progress": ProgressCallback,
    "store": StoreCallback,
}


def resolve_named(entries: Sequence[Union[str, Mapping[str, Any]]]) -> list[object]:
    """Build the built-in callbacks a config names.

    Args:
        entries: Names, or mappings with a ``name`` and constructor options.

    Returns:
        New callback objects, in order.

    Raises:
        InvalidArgumentValueError: For an unknown name or invalid options.
    """
    built: list[object] = []
    for entry in entries:
        options = {"name": entry} if isinstance(entry, str) else dict(entry)
        name = options.pop("name", None)
        if name not in BUILTINS:
            raise errors.InvalidArgumentValueError(
                f"unknown callback {name!r}; built-ins are {', '.join(BUILTINS)}."
            )
        try:
            built.append(BUILTINS[name](**options))
        except TypeError as e:
            raise errors.InvalidArgumentValueError(f"callback {name!r}: {e}") from None
    return built


def check_named(entries: Sequence[Union[str, Mapping[str, Any]]]) -> None:
    """Raise unless every entry names a built-in callback.

    Args:
        entries: Names, or mappings with a ``name`` and constructor options.

    Raises:
        InvalidArgumentValueError: For an unknown name or a non-mapping entry.
    """
    for entry in entries:
        name = entry if isinstance(entry, str) else entry.get("name")
        if name not in BUILTINS:
            raise errors.InvalidArgumentValueError(
                f"unknown callback {name!r}; built-ins are {', '.join(BUILTINS)}."
            )

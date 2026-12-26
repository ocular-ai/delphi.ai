# Author: pstefanou12@
"""Stopping criteria: tests over the measurements of a committed update.

An optimizer exports measurements, a criterion interprets them, and the
algorithm applies the criteria after each update. A criterion keeps its own
state, such as the window of gradient norms, and returns a ``Convergence``
when its test is met::

    criterion = GradientNorm(tol=1e-4, window=5)
    for metrics in measurements:
        if (met := criterion.check(metrics)) is not None:
            break
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import enum
import math
from typing import Optional, Protocol, Union

from delphi.base import errors
from delphi.configs import stopping
from delphi.utils import constants


class StopCriterion(enum.StrEnum):
    """The quantity a stopping test compares to its tolerance."""

    DECREMENT = "Newton decrement^2"
    GRADIENT_NORM = "gradient norm"
    LOSS_CHANGE = "loss change"
    EPOCH_LOSS_CHANGE = "epoch loss change"
    PATIENCE = "epochs without a new best validation loss"
    DUALITY_GAP = "duality gap"
    MODEL = "model"


@dataclasses.dataclass(frozen=True)
class Convergence:
    """The outcome of a stopping test after its last step.

    Attributes:
        converged: Whether the test certifies convergence. False for a test
            that only ends the run, such as patience.
        criterion: The quantity tested, or the phase policy's test.
        value: The criterion's value after the last step.
        tolerance: The value at or below which the optimizer converged.
        steps: The steps taken, or the epochs for an epoch-level test.
        deferred_reason: Why the step could not certify convergence.
        message: The model's own explanation, for the ``MODEL`` criterion.
    """

    converged: bool
    criterion: Union[StopCriterion, constants.ProcedureStop]
    value: float
    tolerance: float
    steps: int
    deferred_reason: Optional[str] = None
    message: Optional[str] = None

    def __str__(self) -> str:
        """Return e.g. "Newton decrement^2 3.1e-05 <= tolerance 1.1e-04 ..."."""
        if self.criterion is StopCriterion.MODEL:
            return self.message or str(self.criterion)
        if self.deferred_reason:
            return (
                f"{self.criterion} test deferred at step {self.steps} "
                f"({self.deferred_reason})"
            )
        relation = "<=" if self.converged else ">"
        return (
            f"{self.criterion} {self.value:.1e} {relation} tolerance "
            f"{self.tolerance:.1e} after {self.steps} steps"
        )


class Criterion(Protocol):
    """A stopping test over the metrics of the latest committed update.

    Attributes:
        requires: The metric names ``check`` reads.
    """

    requires: tuple[str, ...]

    def check(self, metrics: Mapping[str, float]) -> Optional[Convergence]:
        """Test the latest committed update.

        Args:
            metrics: Exported measurements by name.

        Returns:
            A ``Convergence`` when the test is met, else None.

        Raises:
            InvalidArgumentValueError: If a required metric is missing.
            EstimationError: If a required metric is NaN or infinite.
        """

    def state_dict(self) -> dict:
        """Return what ``check`` remembers between updates."""

    def load_state_dict(self, state: dict) -> None:
        """Restore what ``state_dict`` returned."""


def _read(metrics: Mapping[str, float], name: str) -> float:
    """Return a required metric, raising if it is missing or nonfinite."""
    if name not in metrics:
        raise errors.InvalidArgumentValueError(
            f"The metric {name!r} is not exported; a criterion that reads "
            "it would never stop."
        )
    value = float(metrics[name])
    # A NaN fails every comparison, so it would pass a below-tolerance test.
    if not math.isfinite(value):
        raise errors.EstimationError(f"The metric {name!r} is nonfinite: {value}.")
    return value


class GradientNorm:
    """Stop when the mean of the last ``window`` gradient norms is below tol.

    Attributes:
        tol: The norm the window's mean must fall below.
        window: The number of recent norms averaged.
        requires: ``("grad_norm",)``.
    """

    requires: tuple[str, ...] = ("grad_norm",)

    def __init__(self, tol: float = 1e-4, window: int = 5):
        """Create the criterion.

        Args:
            tol: Nonnegative norm threshold.
            window: Positive number of norms averaged.

        Raises:
            InvalidArgumentValueError: If an argument is out of range.
        """
        if not tol >= 0 or window < 1:
            raise errors.InvalidArgumentValueError(
                "GradientNorm needs tol >= 0 and window >= 1."
            )
        self.tol: float = tol
        self.window: int = window
        self._norms: list[float] = []
        self._steps: int = 0

    def check(self, metrics: Mapping[str, float]) -> Optional[Convergence]:
        """Record the step's gradient norm and test the window's mean."""
        self._steps += 1
        self._norms.append(_read(metrics, "grad_norm"))
        del self._norms[: -self.window]
        if len(self._norms) < self.window:
            return None
        mean = sum(self._norms) / self.window
        if mean >= self.tol:
            return None
        return Convergence(
            True, StopCriterion.GRADIENT_NORM, mean, self.tol, self._steps
        )

    def state_dict(self) -> dict:
        """Return the recent norms and the step count."""
        return {"norms": list(self._norms), "steps": self._steps}

    def load_state_dict(self, state: dict) -> None:
        """Restore the recent norms and the step count."""
        self._norms, self._steps = list(state["norms"]), state["steps"]


class Decrement:
    """Stop when the squared Newton decrement is at most a tolerance.

    A repaired solve cannot certify convergence, so such a step never
    stops the run.

    Attributes:
        requires: ``("squared_decrement", "repaired")``.
    """

    requires: tuple[str, ...] = ("squared_decrement", "repaired")

    def __init__(
        self,
        tolerance: Optional[Union[float, Callable[[], float]]] = None,
        default: Optional[Callable[[], float]] = None,
    ):
        """Create the criterion.

        Args:
            tolerance: A threshold, or a callable returning the current one.
                None reads ``default`` instead.
            default: The model's ``decrement_tolerance``.

        Raises:
            InvalidArgumentValueError: If no tolerance source is given.
        """
        if tolerance is None and default is None:
            raise errors.InvalidArgumentValueError(
                "Decrement needs a tolerance or the model's decrement_tolerance."
            )
        source = default if tolerance is None else tolerance
        self._source: Callable[[], float] = (
            source if callable(source) else lambda: source  # type: ignore[assignment,return-value]
        )
        self._pending: Optional[float] = None
        self._steps: int = 0

    def begin_step(self) -> None:
        """Read and validate the tolerance before the update.

        The update can change what the model reports, such as its draw count,
        so the tolerance in force when the step began is the one it meets.

        Raises:
            InvalidArgumentValueError: If the tolerance is not a finite,
                nonnegative number.
        """
        tolerance = self._source()
        if not math.isfinite(tolerance) or tolerance < 0:
            raise errors.InvalidArgumentValueError("Invalid decrement tolerance.")
        self._pending = tolerance

    def check(self, metrics: Mapping[str, float]) -> Optional[Convergence]:
        """Test the step's squared decrement against the tolerance."""
        squared = _read(metrics, "squared_decrement")
        repaired = bool(_read(metrics, "repaired"))
        self._steps += 1
        if self._pending is None:
            self.begin_step()
        tolerance, self._pending = float(self._pending or 0.0), None
        if repaired or squared > tolerance:
            return None
        return Convergence(
            True, StopCriterion.DECREMENT, squared, tolerance, self._steps
        )

    def state_dict(self) -> dict:
        """Return the step count; each step reads the tolerance anew."""
        return {"steps": self._steps}

    def load_state_dict(self, state: dict) -> None:
        """Restore the step count."""
        self._steps = state["steps"]


class LossChange:
    """Stop when the training loss moves by less than tol between updates.

    Attributes:
        tol: The absolute change below which the run stops.
        requires: ``("loss",)``.
    """

    requires: tuple[str, ...] = ("loss",)

    def __init__(self, tol: float = 1e-9):
        """Create the criterion.

        Args:
            tol: Nonnegative loss-change threshold.

        Raises:
            InvalidArgumentValueError: If tol is negative.
        """
        if not tol >= 0:
            raise errors.InvalidArgumentValueError("LossChange needs tol >= 0.")
        self.tol: float = tol
        self._previous: Optional[float] = None
        self._steps: int = 0

    def check(self, metrics: Mapping[str, float]) -> Optional[Convergence]:
        """Compare the step's loss with the previous step's."""
        loss = _read(metrics, "loss")
        self._steps += 1
        previous, self._previous = self._previous, loss
        if previous is None or abs(loss - previous) >= self.tol:
            return None
        return Convergence(
            True, StopCriterion.LOSS_CHANGE, abs(loss - previous), self.tol, self._steps
        )

    def state_dict(self) -> dict:
        """Return the previous loss and the step count."""
        return {"previous": self._previous, "steps": self._steps}

    def load_state_dict(self, state: dict) -> None:
        """Restore the previous loss and the step count."""
        self._previous, self._steps = state["previous"], state["steps"]


def check_epoch_loss(
    losses: Sequence[float], tolerance: Optional[float]
) -> Optional[Convergence]:
    """Test whether the mean training loss has settled between two epochs.

    Args:
        losses: Mean training loss of each epoch so far.
        tolerance: The change below which it has; None is off.

    Returns:
        A ``Convergence`` when the test is met, else None.
    """
    if tolerance is None or len(losses) < 2:
        return None
    change = abs(losses[-1] - losses[-2])
    if change >= tolerance:
        return None
    return Convergence(
        True, StopCriterion.EPOCH_LOSS_CHANGE, change, tolerance, len(losses)
    )


def check_patience(
    losses: Sequence[float], patience: Optional[int]
) -> Optional[Convergence]:
    """Test whether validation has gone ``patience`` passes without a new best.

    Args:
        losses: Mean loss of each validation pass so far.
        patience: The passes to wait; None is off.

    Returns:
        A record with ``converged`` False when patience runs out, as it ends
        the run without certifying the estimate; else None.
    """
    if patience is None or len(losses) <= patience:
        return None
    split = len(losses) - patience
    if min(losses[split:]) < min(losses[:split]):
        return None
    return Convergence(
        False, StopCriterion.PATIENCE, float(patience), float(patience), len(losses)
    )


def build(
    config: Union[
        stopping.GradientNormConfig, stopping.DecrementConfig, stopping.LossChangeConfig
    ],
    optimizer_tolerance: Optional[float] = None,
    model_tolerance: Optional[Callable[[], float]] = None,
) -> Criterion:
    """Build the criterion a config section names.

    Args:
        config: The criterion's section.
        optimizer_tolerance: The optimizer section's decrement tolerance,
            used when the config sets none.
        model_tolerance: The model's ``decrement_tolerance``, used when
            neither sets one.

    Returns:
        A new criterion with fresh state.
    """
    if isinstance(config, stopping.GradientNormConfig):
        return GradientNorm(config.tol, config.window)
    if isinstance(config, stopping.LossChangeConfig):
        return LossChange(config.tol)
    tolerance = (
        config.tolerance if config.tolerance is not None else optimizer_tolerance
    )
    return Decrement(tolerance, default=model_tolerance)

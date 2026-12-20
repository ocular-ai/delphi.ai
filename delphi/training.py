# Author: pstefanou12@
"""Value types shared by models, algorithms and the trainer."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import enum
from typing import Optional, Union
import warnings

import torch as ch

from delphi.algorithms import convergence as criteria
from delphi.base.errors import InvalidArgumentValueError
from delphi.configs import base
from delphi.utils import constants

ModelStopReason = Union[str, criteria.Convergence]


class Limit(enum.StrEnum):
    """The budget a run reached."""

    ITERATIONS = "iterations"
    EPOCHS = "epochs"
    PHASES = "phases"


_REASONS = {
    criteria.StopCriterion.GRADIENT_NORM: constants.StopReason.GRAD_TOL,
    criteria.StopCriterion.LOSS_CHANGE: constants.StopReason.LOSS_TOL,
    criteria.StopCriterion.EPOCH_LOSS_CHANGE: constants.StopReason.LOSS_TOL,
    criteria.StopCriterion.PATIENCE: constants.StopReason.EARLY_STOP,
    criteria.StopCriterion.DECREMENT: constants.StopReason.MODEL_STOP,
    criteria.StopCriterion.MODEL: constants.StopReason.MODEL_STOP,
}


def _deprecated(name: str, instead: str) -> None:
    """Warn that the read-only property name has been replaced."""
    warnings.warn(
        f"RunResult.{name} is deprecated; read {instead}.",
        DeprecationWarning,
        stacklevel=3,
    )


@dataclasses.dataclass(frozen=True)
class StepResult:
    """Record of one logical batch, independent of the number of updates.

    Attributes:
        loss: Detached scalar training loss, absent for a loss-free step.
        metrics: Scalar observations for this batch.
        updates: Completed updates by name. Zero denotes accumulation or a skip.
        stop_reason: Algorithm criterion met on this batch, otherwise None.
    """

    loss: Optional[ch.Tensor] = None
    metrics: dict[str, float] = dataclasses.field(default_factory=dict)
    updates: dict[str, int] = dataclasses.field(default_factory=dict)
    stop_reason: Optional[ModelStopReason] = None

    def __post_init__(self) -> None:
        """Reject records that would corrupt histories or retain a graph."""
        if self.loss is not None and (
            not isinstance(self.loss, ch.Tensor)
            or self.loss.ndim
            or self.loss.requires_grad
        ):
            raise InvalidArgumentValueError(
                "Step loss must be a detached scalar tensor."
            )
        if any(type(count) is not int or count < 0 for count in self.updates.values()):
            raise InvalidArgumentValueError(
                "Update counts must be nonnegative integers."
            )


@dataclasses.dataclass(frozen=True)
class RunResult:  # pylint: disable=too-many-instance-attributes
    """The record of one training run: a warm start or one phase.

    Holds what the run produced and the config it ran under; the estimates
    are derived from the recorded iterates rather than stored beside them.
    """

    stage: str
    algorithm: str
    config: base.DelphiConfig
    param_history: ch.Tensor
    train_losses: ch.Tensor
    val_losses: ch.Tensor
    grad_norms: ch.Tensor
    best_loss_index: Optional[int]
    best_param_index: Optional[int]
    ema_sum: Optional[ch.Tensor]
    ema_steps: int
    iterations: int
    epochs: int
    seconds: float
    # Algorithm-specific facts about the run, from the model's run_metrics.
    metrics: dict
    # The budget reached, and the criterion met; both when on the same step.
    # A limit alone cannot prove convergence.
    limit: Optional[Limit] = None
    convergence: Optional[criteria.Convergence] = None

    updates: dict[str, int] = dataclasses.field(default_factory=dict)
    # Seconds per committed update when the config sets record_times.
    update_times: ch.Tensor = dataclasses.field(
        default_factory=lambda: ch.empty(0, dtype=ch.float64)
    )

    @property
    def stop_reason(self) -> Optional[constants.StopReason]:
        """Return the deprecated reason this run ended, from limit and convergence."""
        _deprecated("stop_reason", "limit and convergence")
        if self.limit is Limit.ITERATIONS:
            return constants.StopReason.MAX_ITERATIONS
        if self.convergence is not None:
            return _REASONS[self.convergence.criterion]
        if self.limit is Limit.EPOCHS:
            return constants.StopReason.MAX_EPOCHS
        return None

    @property
    def model_stop_reason(self) -> Optional[ModelStopReason]:
        """Return the deprecated detail of a model or decrement stop."""
        _deprecated("model_stop_reason", "convergence")
        found = self.convergence
        if found is None:
            return None
        if found.criterion is criteria.StopCriterion.MODEL:
            return found.message
        if found.criterion is criteria.StopCriterion.DECREMENT:
            return found
        return None

    @property
    def best_params(self) -> Optional[ch.Tensor]:
        """Return the iterate at the best validation loss, or None."""
        if self.best_param_index is None or self.param_history.numel() == 0:
            return None
        return self.param_history[self.best_param_index]

    @property
    def best_loss(self) -> Optional[ch.Tensor]:
        """Return the best validation loss, or None."""
        if self.best_loss_index is None:
            return None
        return self.val_losses[self.best_loss_index]

    @property
    def final_params(self) -> Optional[ch.Tensor]:
        """Return the last recorded iterate, or None."""
        if self.param_history.numel() == 0:
            return None
        return self.param_history[-1]

    @property
    def final_loss(self) -> Optional[ch.Tensor]:
        """Return the last validation loss, or None."""
        if len(self.val_losses) == 0:
            return None
        return self.val_losses[-1]

    @property
    def ema_params(self) -> Optional[ch.Tensor]:
        """Return the bias-corrected moving average of the iterates, or None."""
        if self.ema_sum is None:
            return None
        return self.ema_sum / (1 - self.config.ema_decay**self.ema_steps)

    @property
    def avg_params(self) -> Optional[ch.Tensor]:
        """Return the mean of the recorded iterates after the burn-in, or None."""
        if self.param_history.numel() == 0:
            return None
        start = int(self.config.avg_burn_in * len(self.param_history))
        return self.param_history[start:].mean(0)


@dataclasses.dataclass(frozen=True)
class ProcedureResult:
    """The record of a whole procedure: an optional warm start, then phases."""

    warm_start: Optional[RunResult]
    phases: tuple[RunResult, ...]
    stop_reason: Optional[str]
    seconds: float

    converged: bool = False
    # The criterion the last phase met, set by the phase policy.
    phase_convergence: Optional[convergence.Convergence] = None
    # Set when max_phases ended the procedure.
    limit: Optional[Limit] = None

    @property
    def final(self) -> RunResult:
        """Return the last phase, which the estimates come from."""
        return self.phases[-1]

    @property
    def iterations(self) -> int:
        """Return the steps taken across the phases."""
        return sum(phase.iterations for phase in self.phases)

    def series(self, metric: str) -> list:
        """Return one model metric across the phases, in order.

        Args:
            metric: A key of the phases' ``metrics``.

        Returns:
            The metric's value in each phase.
        """
        return [phase.metrics[metric] for phase in self.phases]


@dataclasses.dataclass(frozen=True, kw_only=True)
class RunSettings:
    """Only the iteration, recording and runtime controls the trainer uses."""

    epochs: Optional[int]
    iterations: Optional[int]
    max_phases: Optional[int]
    device: str
    val_interval: Optional[int]
    record_params_every: int
    ema_decay: float
    checkpoint_dir: Optional[str]
    checkpoint_every: int
    tqdm: bool
    record_times: bool
    validation_pass: str

    @classmethod
    def from_config(cls, hp: base.TrainerConfig) -> RunSettings:
        """Select execution controls from the validated stage config.

        Args:
            hp: Resolved settings for the current stage.

        Returns:
            An immutable snapshot without optimizer or estimator options.
        """
        return cls(
            epochs=hp.epochs,
            iterations=hp.iterations,
            max_phases=hp.max_phases,
            device=hp.device,
            val_interval=hp.val_interval,
            record_params_every=hp.record_params_every,
            ema_decay=hp.ema_decay,
            checkpoint_dir=hp.checkpoint_dir,
            checkpoint_every=hp.checkpoint_every,
            tqdm=hp.tqdm,
            record_times=hp.record_times,
            validation_pass=hp.validation_pass,
        )


@dataclasses.dataclass(frozen=True)
class Stage:
    """What one run trains: its config and criterion.

    A criterion of None is the model's own; any other has its parameters
    bound. Only a main phase can have a preceding phase.
    """

    name: str
    config: base.DelphiConfig
    criterion: Optional[Callable] = None
    warm_start: bool = False
    previous: Optional[RunResult] = None
    checkpoint: Optional[dict] = None

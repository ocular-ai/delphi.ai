# Author: pstefanou12@
"""One algorithm per training procedure, with one result per logical step."""

import abc
import dataclasses
from typing import TYPE_CHECKING, Optional

import torch as ch

from delphi.base import errors
from delphi.utils import constants

if TYPE_CHECKING:
    import delphi.delphi
    import delphi.trainer


@dataclasses.dataclass(frozen=True)
class StepResult:
    """Detached observations and completed updates for one input batch."""

    loss: Optional[ch.Tensor] = None
    metrics: dict[str, float] = dataclasses.field(default_factory=dict)
    updates: dict[str, int] = dataclasses.field(default_factory=dict)
    stop_reason: Optional["delphi.delphi.ModelStopReason"] = None


class Algorithm(abc.ABC):
    """Training decisions shared across the phases of a single fit."""

    def __init__(self, model: "delphi.delphi.DelphiModel"):
        self.model = model

    def setup(self, stage: "delphi.trainer.Stage", checkpoint: Optional[dict]) -> None:
        """Initialize the update state for a warm start or phase."""
        del stage, checkpoint

    def pre_phase_hook(self) -> None:
        """Prepare the model for a new phase."""
        self.model.pre_phase_hook()

    @abc.abstractmethod
    def step(self, batch) -> StepResult:
        """Consume a batch, or None for a procedure with its own data."""

    def should_stop(
        self, step: StepResult
    ) -> tuple[bool, Optional["delphi.delphi.ModelStopReason"]]:
        """Let a step supply its own stop reason or use the model criterion."""
        if step.stop_reason is not None:
            return True, step.stop_reason
        return self.model.should_stop()

    def post_phase_hook(
        self, result: "delphi.trainer.RunResult"
    ) -> tuple[bool, Optional[str]]:
        """Decide whether to run another phase."""
        return self.model.post_phase_hook(result)

    def converged(
        self, result: "delphi.trainer.RunResult", reason: Optional[str]
    ) -> bool:
        """Distinguish meeting a criterion from exhausting the run budget."""
        return reason != "max_phases" and result.stop_reason in (
            constants.StopReason.GRAD_TOL,
            constants.StopReason.LOSS_TOL,
            constants.StopReason.MODEL_STOP,
        )

    def run_metrics(self) -> dict:
        """Return observations for the completed run."""
        return self.model.run_metrics()


class ModelUpdates(Algorithm):
    """Run existing solvers that implement their own parameter updates."""

    def step(self, batch) -> StepResult:
        result = self.model.train_batch(batch)
        if result is None:
            raise errors.InvalidArgumentValueError(
                "A model owning its updates must return metrics from train_batch."
            )
        return model_step_result(result)


def model_step_result(result: dict) -> StepResult:
    """Convert a model-owned update without retaining its computation graph."""
    loss = result.get("loss")
    return StepResult(
        loss=None if loss is None else ch.as_tensor(loss).detach(),
        metrics={k: float(v) for k, v in result.items() if k != "loss"},
        updates={"model": 1},
    )

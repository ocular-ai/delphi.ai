# Author: pstefanou12@
"""Learning procedures and stopping decisions for a single stage."""

from collections.abc import Sequence
from typing import Optional

from delphi.algorithms import convergence
import delphi.delphi
import delphi.training
from delphi.utils import constants


class Algorithm:
    """Execute a stage and interpret its observations.

    The default implementation runs a self-contained solver. Subclasses
    implement other update rules. Each warm start and phase gets fresh
    state. Only the previous completed phase crosses the stage boundary.

    Attributes:
        stage: The current stage, including its previous result if present.
        hp: Validated settings for this stage.
        model: The mathematical problem and its parameters.
    """

    def __init__(self, stage: delphi.training.Stage, model: delphi.delphi.DelphiModel):
        """Bind the stage and the model for the lifetime of this algorithm.

        Args:
            stage: Validated settings and optional warm-start objective.
            model: Model being trained.
        """
        self.stage = stage
        self.hp = stage.config
        self.model = model
        if model.owns_updates:
            model.prepare_owned_updates(self.hp, stage.warm_start)

    def state_dict(self) -> dict:
        """Return what a resume needs beyond the model and its optimizers.

        Returns:
            Tensors and numbers; empty for an algorithm without state.
        """
        return {}

    def load_state_dict(self, state: dict) -> None:
        """Restore what ``state_dict`` returned.

        Args:
            state: The saved state.
        """

    def at_boundary(self) -> bool:
        """Return whether the algorithm holds no partial update.

        A checkpoint is valid only when it does, as accumulation between
        two updates cannot be resumed.
        """
        return True

    def step(self, batch: object) -> delphi.training.StepResult:
        """Perform one logical update of a self-contained solver.

        Args:
            batch: Observations, or None for a solver with its own data.

        Returns:
            The completed update, including any observations and stop reason.
        """
        return self.model.train_batch(batch)

    def after_step(
        self, step: delphi.training.StepResult
    ) -> Optional[delphi.training.ModelStopReason]:
        """Check the model's completion signal after an executed update.

        The step's own stop reason, such as the criterion an algorithm met,
        comes first. A step without an update is not checked further.

        Args:
            step: The current batch result.

        Returns:
            A completion reason, or None to continue.
        """
        if step.stop_reason is not None:
            return step.stop_reason
        if not any(step.updates.values()):
            return None
        stop, reason = self.model.should_stop()
        return (reason or constants.StopReason.MODEL_STOP) if stop else None

    def after_validation(self, loss: float) -> None:
        """Observe the validation loss once at the end of an epoch.

        Args:
            loss: Mean loss across the validation batches.
        """

    def after_epoch(
        self, training: Sequence[float], validation: Sequence[float]
    ) -> Optional[convergence.Convergence]:
        """Check the early-stopping tests that need a completed epoch.

        Runs only with ``early_stopping``. ``loss_tol`` certifies
        convergence; ``patience`` only ends the run.

        Args:
            training: Mean training losses by epoch.
            validation: Mean validation losses by epoch.

        Returns:
            The test met, or None to continue.
        """
        if not self.hp.early_stopping:
            return None
        if (
            self.hp.loss_tol is not None
            and len(training) > 1
            and abs(training[-1] - training[-2]) < self.hp.loss_tol
        ):
            return convergence.Convergence(
                True,
                convergence.StopCriterion.EPOCH_LOSS_CHANGE,
                abs(training[-1] - training[-2]),
                self.hp.loss_tol,
                len(training),
            )
        if self.hp.patience is not None and len(validation) > self.hp.patience:
            split = len(validation) - self.hp.patience
            if min(validation[split:]) >= min(validation[:split]):
                return convergence.Convergence(
                    False,
                    convergence.StopCriterion.PATIENCE,
                    float(self.hp.patience),
                    float(self.hp.patience),
                    len(validation),
                )
        return None

    def post_phase_hook(
        self, result: delphi.training.RunResult
    ) -> tuple[bool, Optional[str]]:
        """Decide whether another phase is needed.

        Args:
            result: Record of the completed phase.

        Returns:
            Whether to stop and the corresponding reason.
        """
        return self.model.post_phase_hook(result)

    def converged(
        self, result: delphi.training.RunResult, reason: Optional[str]
    ) -> bool:
        """Distinguish a met criterion from a depleted budget.

        Args:
            result: Final phase of the procedure.
            reason: Reason for ending the sequence of phases.

        Returns:
            Whether the last phase met a criterion that certifies convergence.
        """
        return (
            reason != constants.ProcedureStop.PHASE_LIMIT
            and result.convergence is not None
            and result.convergence.converged
        )

    def run_metrics(self) -> dict:
        """Return the model's observations for the completed run."""
        return self.model.run_metrics()

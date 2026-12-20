# Author: pstefanou12@
"""Learning procedures and stopping decisions for a single stage."""

from collections.abc import Sequence
from typing import Optional

from delphi.algorithms import phases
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

    def step(self, batch: object) -> delphi.training.StepResult:
        """Perform one logical update of a self-contained solver.

        Args:
            batch: Observations, or None for a solver with its own data.

        Returns:
            The completed update, including any observations and stop reason.
        """
        return self.model.train_batch(batch)

    def after_step(
        self, step: delphi.training.StepResult, norms: Sequence[float]
    ) -> Optional[delphi.training.ModelStopReason]:
        """Check convergence only for an executed training update.

        Args:
            step: The current batch result.
            norms: Gradient norms recorded during this stage.

        Returns:
            A completion reason, or None to continue.
        """
        if step.stop_reason is not None:
            return step.stop_reason
        if not any(step.updates.values()):
            return None
        if self.hp.early_stopping and self.hp.grad_tol > 0:
            window = self.hp.grad_tol_window
            if (
                len(norms) >= window
                and sum(norms[-window:]) / window < self.hp.grad_tol
            ):
                return constants.StopReason.GRAD_TOL
        stop, reason = self.model.should_stop()
        return (reason or constants.StopReason.MODEL_STOP) if stop else None

    def after_validation(self, loss: float) -> None:
        """Observe the validation loss once at the end of an epoch.

        Args:
            loss: Mean loss across the validation batches.
        """

    def after_epoch(
        self, training: Sequence[float], validation: Sequence[float]
    ) -> Optional[constants.StopReason]:
        """Check tolerances that require a completed epoch.

        Args:
            training: Mean training losses by epoch.
            validation: Mean validation losses by epoch.

        Returns:
            The satisfied criterion, or None to continue.
        """
        if not self.hp.early_stopping:
            return None
        if (
            self.hp.loss_tol is not None
            and len(training) > 1
            and abs(training[-1] - training[-2]) < self.hp.loss_tol
        ):
            return constants.StopReason.LOSS_TOL
        if self.hp.patience is not None and len(validation) > self.hp.patience:
            split = len(validation) - self.hp.patience
            if min(validation[split:]) >= min(validation[:split]):
                return constants.StopReason.EARLY_STOP
        return None

    def converged(
        self, result: delphi.training.RunResult, reason: Optional[str]
    ) -> bool:
        """Distinguish a met criterion from a depleted budget.

        Args:
            result: Final phase of the procedure.
            reason: Reason for ending the sequence of phases.

        Returns:
            Whether the procedure satisfied a convergence criterion.
        """
        return reason != constants.ProcedureStop.PHASE_LIMIT and result.stop_reason in (
            constants.StopReason.GRAD_TOL,
            constants.StopReason.LOSS_TOL,
            constants.StopReason.MODEL_STOP,
        )

    def describe(self, policy: Optional[phases.PhasePolicy] = None) -> str:
        """Name what ran, for the run's record.

        Args:
            policy: The phase policy of a main phase, or None.

        Returns:
            The class name; a composed algorithm adds its parts.
        """
        return type(self).__name__

    def run_metrics(self) -> dict:
        """Return the model's observations for the completed run."""
        return self.model.run_metrics()

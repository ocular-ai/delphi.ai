# Author: pstefanou12@
"""Learning procedures and stopping decisions for a single stage."""

from collections.abc import Sequence
from typing import Optional

import torch.optim.lr_scheduler

from delphi import delphi
from delphi import training as training_lib
from delphi.algorithms import convergence, phases
from delphi.configs import base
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

    def __init__(self, stage: training_lib.Stage, model: delphi.DelphiModel):
        """Bind the stage and the model for the lifetime of this algorithm.

        Args:
            stage: Validated settings and optional warm-start objective.
            model: Model being trained.
        """
        self.stage: training_lib.Stage = stage
        self.hp: base.DelphiConfig = stage.config
        self.model: delphi.DelphiModel = model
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

    def step(self, batch: object) -> training_lib.StepResult:
        """Perform one logical update of a self-contained solver.

        Args:
            batch: Observations, or None for a solver with its own data.

        Returns:
            The completed update, including any observations and stop reason.
        """
        return self.model.train_batch(batch)

    def after_step(
        self, step: training_lib.StepResult
    ) -> Optional[training_lib.ModelStopReason]:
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
        """Advance the metric-based schedules on a configured validation pass.

        Args:
            loss: Mean loss across the validation batches.
        """
        for schedule in self.model.schedules.values():
            if isinstance(schedule, torch.optim.lr_scheduler.ReduceLROnPlateau):
                schedule.step(loss)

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
        return self.check_patience(validation)

    def check_patience(
        self, validation: Sequence[float]
    ) -> Optional[convergence.Convergence]:
        """Stop after ``patience`` validation passes without a new best.

        Runs only with ``early_stopping``; the trainer calls it after each
        configured validation pass.

        Args:
            validation: Mean losses of the configured validation passes.

        Returns:
            A non-converged ``Convergence`` when patience runs out, else None.
        """
        patience = self.hp.patience
        if not self.hp.early_stopping or patience is None:
            return None
        if len(validation) <= patience:
            return None
        split = len(validation) - patience
        if min(validation[split:]) < min(validation[:split]):
            return None
        return convergence.Convergence(
            False,
            convergence.StopCriterion.PATIENCE,
            float(patience),
            float(patience),
            len(validation),
        )

    def converged(self, result: training_lib.RunResult, reason: Optional[str]) -> bool:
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

    def describe(self, policy: Optional[phases.PhasePolicy] = None) -> str:
        """Name what ran, for the run's record.

        Args:
            policy: The phase policy of a main phase, or None.

        Returns:
            The class name; a composed algorithm adds its parts.
        """
        return type(self).__name__

    @classmethod
    def summary_rows(
        cls, procedure: training_lib.ProcedureResult
    ) -> list[tuple[str, str]]:
        """Return report rows specific to this algorithm.

        Args:
            procedure: A procedure this algorithm ran.

        Returns:
            Label and value pairs, after the rows every algorithm shares.
        """
        del procedure
        return []

    def run_metrics(self) -> dict:
        """Return the model's observations for the completed run."""
        return self.model.run_metrics()

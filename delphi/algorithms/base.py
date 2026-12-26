# Author: pstefanou12@
"""Learning procedures and stopping decisions for a single stage."""

from typing import Optional

from torch.optim import lr_scheduler

from delphi import delphi, training
from delphi.algorithms import convergence, phases
from delphi.configs import base
from delphi.utils import constants


class Algorithm:
    """Make the updates of one stage and interpret its observations.

    The default implementation runs a self-contained solver. Subclasses
    implement other update rules. Each warm start and phase gets fresh
    state. Only the previous completed phase crosses the stage boundary.

    Attributes:
        stage: The current stage, including its previous result if present.
        hp: The stage's validated config. It configures the whole procedure:
            its budget, optimizers and stopping tests, and the model's fields.
        model: The mathematical problem and its parameters.
    """

    def __init__(self, stage: training.Stage, model: delphi.DelphiModel):
        """Bind the stage and the model for the lifetime of this algorithm.

        Args:
            stage: Validated settings and optional warm-start objective.
            model: Model being trained.
        """
        self.stage: training.Stage = stage
        self.hp: base.DelphiConfig = stage.config
        self.model: delphi.DelphiModel = model
        # A solver such as L1Regression makes its updates in train_batch.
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

    def step(self, batch: Optional[training.Batch]) -> training.StepResult:
        """Perform one logical update of a self-contained solver.

        Args:
            batch: Observations, or None for a solver with its own data.

        Returns:
            The completed update, including any observations and stop reason.
        """
        return self.model.train_batch(batch)

    def after_step(
        self, step: training.StepResult
    ) -> Optional[convergence.Convergence]:
        """Check the model's completion signal after an executed update.

        The criterion the step itself met comes first. A step without an
        update is not checked further.

        Args:
            step: The current batch result.

        Returns:
            The criterion met, or None to continue.
        """
        if step.convergence is not None:
            return step.convergence
        if not any(step.updates.values()):
            return None
        return self.model.should_stop()

    def after_validation(self, loss: float) -> None:
        """Advance the metric-based schedules on a configured validation pass.

        Args:
            loss: Mean loss across the validation batches.
        """
        for schedule in self.model.schedules.values():
            if isinstance(schedule, lr_scheduler.ReduceLROnPlateau):
                schedule.step(loss)

    def converged(self, result: training.RunResult, reason: Optional[str]) -> bool:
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
    def summary_rows(cls, procedure: training.ProcedureResult) -> list[tuple[str, str]]:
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

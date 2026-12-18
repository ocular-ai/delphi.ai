# Author: pstefanou12@
"""Phase termination for a sequence of loss sublevel sets."""

from typing import TYPE_CHECKING, Optional

from delphi.algorithms.psgd import PSGD

if TYPE_CHECKING:
    import delphi.trainer


class ProgressiveSublevel(PSGD):
    """Compare the best losses across successively wider sublevel sets."""

    _previous_phase_loss: Optional[float] = None

    def converged(
        self, result: "delphi.trainer.RunResult", reason: Optional[str]
    ) -> bool:
        if reason in ("phase_loss_converged", "phase_relative_loss_converged"):
            return True
        if reason == "phase_loss_increasing":
            return False
        return super().converged(result, reason)

    def _phase_converged(
        self, result: "delphi.trainer.RunResult"
    ) -> tuple[bool, Optional[str]]:
        """Compare this phase's best loss with the previous phase's."""
        previous, self._previous_phase_loss = (
            self._previous_phase_loss,
            None if result.best_loss is None else float(result.best_loss),
        )
        current = self._previous_phase_loss
        if previous is None or current is None:
            return False, None
        hp = self.model.hyperparameters
        improvement = previous - current
        if hp.phase_loss_tol is not None and abs(improvement) <= hp.phase_loss_tol:
            return True, "phase_loss_converged"
        relative = abs(improvement) / (abs(previous) + 1e-10)
        if (
            hp.phase_relative_loss_tol is not None
            and relative <= hp.phase_relative_loss_tol
        ):
            return True, "phase_relative_loss_converged"
        if (
            hp.phase_loss_increase_tol is not None
            and -improvement > hp.phase_loss_increase_tol
        ):
            return True, "phase_loss_increasing"
        return False, None

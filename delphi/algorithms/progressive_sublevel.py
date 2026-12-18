# Author: pstefanou12@
"""Phase termination for a sequence of loss sublevel sets."""

from typing import Optional

from delphi.algorithms.psgd import PSGD
import delphi.training
from delphi.utils import constants

_RELATIVE_FLOOR = 1e-10


class ProgressiveSublevel(PSGD):
    """Compare the best losses across successively wider sublevel sets."""

    def converged(
        self, result: delphi.training.RunResult, reason: Optional[str]
    ) -> bool:
        if reason in (
            constants.ProcedureStop.ABSOLUTE,
            constants.ProcedureStop.RELATIVE,
        ):
            return True
        if reason == constants.ProcedureStop.INCREASE:
            return False
        return super().converged(result, reason)

    def _phase_converged(
        self, result: delphi.training.RunResult
    ) -> tuple[bool, Optional[str]]:
        """Compare this phase's best loss with the previous phase's."""
        prior = self.stage.previous
        if prior is None or prior.best_loss is None or result.best_loss is None:
            return False, None
        previous = float(prior.best_loss)
        improvement = previous - float(result.best_loss)
        if (
            self.hp.phase_loss_tol is not None
            and abs(improvement) <= self.hp.phase_loss_tol
        ):
            return True, constants.ProcedureStop.ABSOLUTE
        relative = abs(improvement) / (abs(previous) + _RELATIVE_FLOOR)
        if (
            self.hp.phase_relative_loss_tol is not None
            and relative <= self.hp.phase_relative_loss_tol
        ):
            return True, constants.ProcedureStop.RELATIVE
        if (
            self.hp.phase_loss_increase_tol is not None
            and -improvement > self.hp.phase_loss_increase_tol
        ):
            return True, constants.ProcedureStop.INCREASE
        return False, None

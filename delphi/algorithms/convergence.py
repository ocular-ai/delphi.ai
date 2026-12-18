# Author: pstefanou12@
"""Algorithm decisions made from observations of a completed update."""

import dataclasses
import enum
import math
from typing import Optional

from delphi.base.errors import InvalidArgumentValueError
from delphi.optim.newton import NewtonDiagnostics


class StopCriterion(enum.StrEnum):
    """The quantity a stopping test compares to its tolerance."""

    DECREMENT = "Newton decrement^2"


@dataclasses.dataclass(frozen=True)
class Convergence:
    """The outcome of a stopping test after its last step.

    Attributes:
        converged: Whether value has fallen to the tolerance.
        criterion: The quantity tested.
        value: The criterion's value after the last step.
        tolerance: The value at or below which the optimizer converged.
        steps: The steps taken.
        deferred_reason: Why the step could not certify convergence.
    """

    converged: bool
    criterion: StopCriterion
    value: float
    tolerance: float
    steps: int
    deferred_reason: Optional[str] = None

    def __str__(self) -> str:
        """Return e.g. "Newton decrement^2 3.1e-05 <= tolerance 1.1e-04 ..."."""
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


def check_decrement(diagnostics: NewtonDiagnostics, tolerance: float) -> Convergence:
    """Evaluate the squared decrement using the pre-update tolerance.

    Args:
        diagnostics: Measurement from a successfully committed Newton step.
        tolerance: Finite nonnegative threshold supplied by the procedure.

    Returns:
        The decision and the values that justify it. A repaired solve
        cannot certify convergence.

    Raises:
        InvalidArgumentValueError: If the threshold is invalid.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise InvalidArgumentValueError(
            "A decrement tolerance must be finite and nonnegative."
        )
    return Convergence(
        converged=not diagnostics.repaired
        and diagnostics.squared_decrement <= tolerance,
        criterion=StopCriterion.DECREMENT,
        value=diagnostics.squared_decrement,
        tolerance=tolerance,
        steps=diagnostics.steps,
        deferred_reason="curvature retry" if diagnostics.repaired else None,
    )

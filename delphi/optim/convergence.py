# Author: pstefanou12@
"""What an optimizer reports about whether, and how, it converged.

Usage::

    status = optimizer.convergence
    if status is not None and status.converged:
        print(status)  # Newton decrement^2 3.1e-05 <= tolerance 1.1e-04 ...
"""

import dataclasses
import enum
from typing import Optional


class StopCriterion(enum.StrEnum):
    """The quantity an optimizer's stopping test compares to its tolerance."""

    DECREMENT = "Newton decrement^2"


@dataclasses.dataclass(frozen=True)
class Convergence:
    """The outcome of an optimizer's stopping test after its last step.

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

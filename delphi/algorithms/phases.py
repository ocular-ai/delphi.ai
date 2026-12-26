# Author: pstefanou12@
"""Phase policies: what to do between successive runs of one problem.

After each phase the trainer asks the policy whether the phase met a
criterion (``evaluate``), whether another phase can follow (``settled``)
and, if one will, to change the problem (``prepare_next``). ``SinglePhase``
trains once. ``widening_sublevel`` and ``multiplier_search`` hold the others.
"""

import abc
from typing import ClassVar, Optional

from delphi import training
from delphi.algorithms import convergence
from delphi.utils import constants


class PhasePolicy(abc.ABC):
    """Decides, after each phase, whether and how to run another.

    An ``Algorithm`` makes the updates inside a phase; a policy never does.

    Attributes:
        name: Policy name for run records.
    """

    name: ClassVar[str]

    def evaluate(self, run: training.RunResult) -> Optional[convergence.Convergence]:
        """Report the criterion the finished phase met, if any.

        Call once per phase, in order.

        Args:
            run: Record of the finished phase.

        Returns:
            The criterion met, whose ``converged`` says whether it certifies
            convergence, or None. By default one phase has nothing to
            compare with.
        """
        return None

    @abc.abstractmethod
    def settled(self, run: training.RunResult) -> Optional[str]:
        """Say why no further phase can change the problem.

        Args:
            run: Record of the finished phase.

        Returns:
            The reason, or None if ``prepare_next`` can still change it.
        """

    def prepare_next(self) -> None:  # noqa: B027
        """Change the problem for the next phase; by default, leave it."""

    def state_dict(self) -> dict:
        """Return what a resume in a later phase needs; nothing by default."""
        return {}

    def load_state_dict(  # noqa: B027
        self, state: dict, previous: Optional[training.RunResult]
    ) -> None:
        """Restore the policy.

        Args:
            state: What ``state_dict`` returned.
            previous: The last finished phase, or None in the first.
        """


class SinglePhase(PhasePolicy):
    """Train once."""

    name = "SinglePhase"

    def settled(self, run: training.RunResult) -> Optional[str]:
        """Return the single-phase reason."""
        return constants.ProcedureStop.SINGLE

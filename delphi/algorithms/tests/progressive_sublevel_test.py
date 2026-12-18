# Author: pstefanou12@
"""Compare phase losses without a distribution or sampled objective."""

from types import SimpleNamespace

import pytest

from delphi.algorithms.progressive_sublevel import ProgressiveSublevel
from delphi.algorithms.tests.quadratic import Quadratic
from delphi.utils import constants


@pytest.mark.parametrize(
    "settings,loss,reason,success",
    [
        ({"phase_loss_tol": 0.01}, 10.005, constants.ProcedureStop.ABSOLUTE, True),
        (
            {"phase_relative_loss_tol": 0.02},
            9.9,
            constants.ProcedureStop.RELATIVE,
            True,
        ),
        ({"phase_loss_increase_tol": 1}, 12, constants.ProcedureStop.INCREASE, False),
    ],
)
def test_phase_comparison(settings, loss, reason, success):
    model = Quadratic(project=False, **settings)
    previous = SimpleNamespace(best_loss=10.0)
    algorithm = ProgressiveSublevel(model.stage(previous=previous), model)
    current = SimpleNamespace(best_loss=loss)
    assert algorithm._phase_converged(current) == (True, reason)
    assert algorithm.converged(current, reason) is success


def test_first_phase_has_no_comparison():
    model = Quadratic(project=False)
    algorithm = ProgressiveSublevel(model.stage(), model)
    assert algorithm._phase_converged(SimpleNamespace(best_loss=1)) == (False, None)

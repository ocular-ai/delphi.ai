# Author: pstefanou12@
"""What an algorithm decides after an update, on a scalar quadratic."""

from typing import Optional

import pytest
from torch import optim
from torch.optim import lr_scheduler

from delphi import training
from delphi.algorithms import base, convergence
from delphi.algorithms.tests import quadratic


@pytest.fixture(name="model")
def _model() -> quadratic.Quadratic:
    return quadratic.Quadratic()


def _met(message: str) -> convergence.Convergence:
    return convergence.Convergence(
        True, convergence.StopCriterion.MODEL, 0.0, 0.0, 1, message=message
    )


@pytest.mark.parametrize(
    "updates,step,model_stop,expected",
    [
        (1, _met("step"), _met("model"), _met("step")),
        (1, None, _met("model"), _met("model")),
        (0, None, _met("model"), None),
        (1, None, None, None),
    ],
    ids=["step first", "then the model", "no update, no check", "neither"],
)
def test_after_step_returns_the_criterion_met(
    model: quadratic.Quadratic,
    updates: int,
    step: Optional[convergence.Convergence],
    model_stop: Optional[convergence.Convergence],
    expected: Optional[convergence.Convergence],
):
    model.should_stop = lambda: model_stop  # type: ignore[method-assign]
    algorithm = base.Algorithm(model.stage(), model)
    result = training.StepResult(updates={"optimizer": updates}, convergence=step)
    assert algorithm.after_step(result) == expected


def test_a_solver_that_owns_its_updates_follows_the_plateau_schedule(
    model: quadratic.Quadratic,
):
    optimizer = optim.SGD(model.parameters(), lr=1.0)
    model.schedules = {"main": lr_scheduler.ReduceLROnPlateau(optimizer, patience=0)}
    algorithm = base.Algorithm(model.stage(), model)
    for loss in (1.0, 1.0):
        algorithm.after_validation(loss)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)

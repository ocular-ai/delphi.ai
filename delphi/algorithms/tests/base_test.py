# Author: pstefanou12@
"""Stopping rules shared by learning procedures."""

import pytest
from torch import optim
from torch.optim import lr_scheduler

from delphi import training
from delphi.algorithms import base, convergence
from delphi.algorithms.tests import quadratic


def test_step_reason_comes_first_and_a_skipped_update_is_not_checked():
    model = quadratic.Quadratic()
    algorithm = base.Algorithm(model.stage(), model)
    updated = training.StepResult(updates={"optimizer": 1})
    assert algorithm.after_step(training.StepResult(stop_reason="done")) == "done"
    assert algorithm.after_step(updated) is None
    model.should_stop = lambda: (True, None)
    skipped = training.StepResult(updates={"optimizer": 0})
    assert algorithm.after_step(skipped) is None
    assert algorithm.after_step(updated) == "model_stop"
    model.should_stop = lambda: (True, "gap")
    assert algorithm.after_step(updated) == "gap"


def test_epoch_stopping_is_opt_in():
    for enabled in (True, False):
        model = quadratic.Quadratic(early_stopping=enabled, loss_tol=0.01, patience=2)
        algorithm = base.Algorithm(model.stage(), model)
        assert algorithm.after_epoch([1], [1, 2]) is None
        loss = algorithm.after_epoch([1, 1], [])
        patience = algorithm.after_epoch([], [1, 2, 3])
        if not enabled:
            assert loss is None and patience is None
            continue
        assert loss.criterion is convergence.StopCriterion.EPOCH_LOSS_CHANGE
        assert loss.converged
        assert patience.criterion is convergence.StopCriterion.PATIENCE
        assert not patience.converged


def test_validation_patience_counts_epochs_since_the_last_best():
    model = quadratic.Quadratic(early_stopping=True, patience=2)
    algorithm = base.Algorithm(model.stage(), model)
    assert algorithm.after_epoch([], [3, 1, 2]) is None
    stopped = algorithm.after_epoch([], [3, 1, 2, 1])
    assert stopped.criterion is convergence.StopCriterion.PATIENCE
    assert stopped.steps == 4


def test_every_algorithm_steps_the_plateau_schedule():
    """A solver that owns its updates still follows its schedules."""
    model = quadratic.Quadratic(lr=1.0)
    optimizer = optim.SGD(model.parameters(), lr=1.0)
    model.schedules = {"main": lr_scheduler.ReduceLROnPlateau(optimizer, patience=0)}
    algorithm = base.Algorithm(model.stage(), model)
    for loss in (1.0, 1.0):
        algorithm.after_validation(loss)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)

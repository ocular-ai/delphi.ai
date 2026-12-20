# Author: pstefanou12@
"""Stopping rules shared by learning procedures."""

from delphi.algorithms import convergence
from delphi.algorithms.base import Algorithm
from delphi.algorithms.tests.quadratic import Quadratic
import delphi.training


def test_step_reason_comes_first_and_a_skipped_update_is_not_checked():
    model = Quadratic()
    algorithm = Algorithm(model.stage(), model)
    updated = delphi.training.StepResult(updates={"optimizer": 1})
    assert (
        algorithm.after_step(delphi.training.StepResult(stop_reason="done")) == "done"
    )
    assert algorithm.after_step(updated) is None
    model.should_stop = lambda: (True, None)
    skipped = delphi.training.StepResult(updates={"optimizer": 0})
    assert algorithm.after_step(skipped) is None
    assert algorithm.after_step(updated) == "model_stop"
    model.should_stop = lambda: (True, "gap")
    assert algorithm.after_step(updated) == "gap"


def test_epoch_stopping_is_opt_in():
    for enabled in (True, False):
        model = Quadratic(early_stopping=enabled, loss_tol=0.01, patience=2)
        algorithm = Algorithm(model.stage(), model)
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
    model = Quadratic(early_stopping=True, patience=2)
    algorithm = Algorithm(model.stage(), model)
    assert algorithm.after_epoch([], [3, 1, 2]) is None
    stopped = algorithm.after_epoch([], [3, 1, 2, 1])
    assert stopped.criterion is convergence.StopCriterion.PATIENCE
    assert stopped.steps == 4

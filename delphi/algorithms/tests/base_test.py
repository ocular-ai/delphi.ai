# Author: pstefanou12@
"""Stopping rules shared by learning procedures."""

from delphi.algorithms.base import Algorithm
from delphi.algorithms.tests.quadratic import Quadratic
import delphi.training
from delphi.utils import constants


def test_step_signal_and_gradient_window_require_distinct_evidence():
    model = Quadratic(early_stopping=True, grad_tol=0.1, grad_tol_window=2)
    algorithm = Algorithm(model.stage(), model)
    updated = delphi.training.StepResult(updates={"optimizer": 1})
    assert (
        algorithm.after_step(delphi.training.StepResult(stop_reason="done"), [])
        == "done"
    )
    assert (
        algorithm.after_step(
            delphi.training.StepResult(updates={"optimizer": 0}), [0, 0]
        )
        is None
    )
    assert algorithm.after_step(updated, [0]) is None
    assert algorithm.after_step(updated, [1, 0]) is None
    assert algorithm.after_step(updated, [1, 0, 0]) == constants.StopReason.GRAD_TOL


def test_epoch_stopping_is_opt_in():
    for enabled in (True, False):
        model = Quadratic(early_stopping=enabled, loss_tol=0.01, patience=2)
        algorithm = Algorithm(model.stage(), model)
        assert algorithm.after_epoch([1], [1, 2]) is None
        assert algorithm.after_epoch([1, 1], []) == (
            constants.StopReason.LOSS_TOL if enabled else None
        )
        assert algorithm.after_epoch([], [1, 2, 3]) == (
            constants.StopReason.EARLY_STOP if enabled else None
        )


def test_validation_patience_counts_epochs_since_the_last_best():
    model = Quadratic(early_stopping=True, patience=2)
    algorithm = Algorithm(model.stage(), model)
    assert algorithm.after_epoch([], [3, 1, 2]) is None
    assert algorithm.after_epoch([], [3, 1, 2, 1]) == constants.StopReason.EARLY_STOP

# Author: pstefanou12@
"""Gradient updates for a scalar quadratic."""

import math

import pytest

from delphi.algorithms import gradient_descent
from delphi.algorithms.tests import quadratic
from delphi.base import errors


def test_accumulation_averages_gradients_and_reports_one_update():
    model = quadratic.Quadratic(lr=0.5, accumulate_grad_batches=2)
    algorithm = gradient_descent.GradientDescent(model.stage(), model)
    first = algorithm.step(0)
    assert first.updates == {"optimizer": 0}
    assert first.loss.item() == 2 and not first.loss.requires_grad
    assert first.metrics == {"weight": 2}
    second = algorithm.step(2)
    assert second.updates == {"optimizer": 1}
    assert second.metrics == {"weight": 1.5}


def test_newton_uses_explicit_tolerance_before_model_default():
    model = quadratic.Quadratic(optimizer="newton", newton_tolerance=5.0)
    algorithm = gradient_descent.GradientDescent(model.stage(), model)
    result = algorithm.step(0)
    assert result.stop_reason.converged
    assert result.stop_reason.tolerance == 5
    assert result.metrics["squared_decrement"] == pytest.approx(4)
    assert result.metrics["repaired"] == 0


def test_dynamic_tolerance_is_read_before_each_solve(monkeypatch):
    model = quadratic.Quadratic(optimizer="newton")
    thresholds = iter([0, 10])
    monkeypatch.setattr(model, "decrement_tolerance", lambda: next(thresholds))
    algorithm = gradient_descent.GradientDescent(model.stage(), model)
    assert algorithm.step(0).stop_reason is None
    assert algorithm.step(0).stop_reason.tolerance == 10


def test_invalid_tolerance_prevents_parameter_mutation(monkeypatch):
    model = quadratic.Quadratic(optimizer="newton")
    monkeypatch.setattr(model, "decrement_tolerance", lambda: math.nan)
    algorithm = gradient_descent.GradientDescent(model.stage(), model)
    with pytest.raises(errors.InvalidArgumentValueError, match="tolerance"):
        algorithm.step(0)
    assert model.weight.item() == 2
    assert algorithm.optimizer.diagnostics is None

# Author: pstefanou12@
"""Projection timing, measurements and invalid projector outputs."""

import pytest
import torch as ch

from delphi.algorithms import gradient_descent, projector
from delphi.algorithms.tests import quadratic
from delphi.base import errors


def test_projection_follows_committed_updates_only():
    calls = []

    def project(value):
        calls.append(value.item())
        return value.clamp_(max=1)

    model = quadratic.Quadratic(
        project=True,
        projection_set=project,
        optimizer={"name": "sgd", "lr": 0.25},
        accumulate_grad_batches=2,
    )
    algorithm = gradient_descent.GradientDescent(model.stage(), model)
    algorithm.step(0)
    assert calls == []
    algorithm.step(0)
    assert calls == [1.5]
    assert model.weight.item() == 1
    metrics = algorithm.run_metrics()
    assert metrics["projections"] == 1
    assert metrics["projection_distance"] == 0.5
    assert metrics["projection_enabled"]


def test_a_projection_that_does_not_move_the_parameters_is_not_counted():
    model = quadratic.Quadratic(
        project=True,
        projection_set=lambda value: value,
        optimizer={"name": "sgd", "lr": 0.25},
    )
    algorithm = gradient_descent.GradientDescent(model.stage(), model)
    algorithm.step(0)
    assert algorithm.run_metrics()["projections"] == 0


@pytest.mark.parametrize("bound,kept", [(1.5, 0.25), (-1.0, 4.0)])
def test_the_decrement_measures_the_step_a_projection_keeps(bound, kept):
    # The step goes from 2 to 0 on unit curvature; the bound at 1.5 keeps 0.5.
    model = quadratic.Quadratic(
        project=True,
        projection_set=lambda value: value.clamp(min=bound),
        optimizer={"name": "newton", "damping_threshold": 100.0, "ridge": 0.0},
    )
    algorithm = gradient_descent.GradientDescent(model.stage(), model)
    result = algorithm.step(0)
    assert result.metrics["squared_decrement"] == pytest.approx(kept)


@pytest.mark.parametrize("disabled,warm", [(True, False), (False, True)])
def test_projection_can_be_skipped(disabled, warm):
    model = quadratic.Quadratic(
        project=not disabled,
        projection_set=lambda value: pytest.fail("unexpected projection"),
    )
    algorithm = gradient_descent.GradientDescent(model.stage(warm_start=warm), model)
    algorithm.step(0)
    assert algorithm.projector is None
    metrics = algorithm.run_metrics()
    assert metrics["projections"] == 0
    assert not metrics["projection_enabled"]


def test_the_set_none_selects_no_projector():
    model = quadratic.Quadratic(project=True, projection_set="none")
    assert projector.Projector.select(model.stage(), model) is None


@pytest.mark.parametrize(
    "project,error",
    [
        (lambda x: None, errors.InvalidArgumentTypeError),
        (lambda x: x.expand(2), errors.InvalidArgumentValueError),
        (lambda x: x.double(), errors.InvalidArgumentValueError),
        (lambda x: x * ch.nan, errors.InvalidArgumentValueError),
    ],
)
def test_projection_checks_the_tensor_contract(project, error):
    model = quadratic.Quadratic(project=True, projection_set=project)
    algorithm = gradient_descent.GradientDescent(model.stage(), model)
    with pytest.raises(error, match="Projection"):
        algorithm.step(0)


def test_the_run_reports_its_parts():
    model = quadratic.Quadratic(project=True, projection_set=lambda value: value)
    algorithm = gradient_descent.GradientDescent(model.stage(), model)
    assert algorithm.describe() == "GradientDescent[sgd] + Projector(callable)"
    plain = quadratic.Quadratic()
    assert (
        gradient_descent.GradientDescent(plain.stage(), plain).describe()
        == "GradientDescent[sgd]"
    )

# Author: pstefanou12@
"""Projection timing, measurements and invalid projector outputs."""

import pytest
import torch as ch

from delphi.algorithms.gradient_descent import GradientDescent
from delphi.algorithms.projector import Projector
from delphi.algorithms.tests.quadratic import Quadratic
from delphi.base.errors import InvalidArgumentTypeError, InvalidArgumentValueError


def test_projection_follows_committed_updates_only():
    calls = []

    def project(value):
        calls.append(value.item())
        return value.clamp_(max=1)

    model = Quadratic(
        project=True, projection_set=project, lr=0.25, accumulate_grad_batches=2
    )
    algorithm = GradientDescent(model.stage(), model)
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
    model = Quadratic(project=True, projection_set=lambda value: value, lr=0.25)
    algorithm = GradientDescent(model.stage(), model)
    algorithm.step(0)
    assert algorithm.run_metrics()["projections"] == 0


@pytest.mark.parametrize("disabled,warm", [(True, False), (False, True)])
def test_projection_can_be_skipped(disabled, warm):
    model = Quadratic(
        project=not disabled,
        projection_set=lambda value: pytest.fail("unexpected projection"),
    )
    algorithm = GradientDescent(model.stage(warm_start=warm), model)
    algorithm.step(0)
    assert algorithm.projector is None
    metrics = algorithm.run_metrics()
    assert metrics["projections"] == 0
    assert not metrics["projection_enabled"]


def test_the_set_none_selects_no_projector():
    model = Quadratic(project=True, projection_set="none")
    assert Projector.select(model.stage(), model) is None


@pytest.mark.parametrize(
    "project,error",
    [
        (lambda x: None, InvalidArgumentTypeError),
        (lambda x: x.expand(2), InvalidArgumentValueError),
        (lambda x: x.double(), InvalidArgumentValueError),
        (lambda x: x * ch.nan, InvalidArgumentValueError),
    ],
)
def test_projection_checks_the_tensor_contract(project, error):
    model = Quadratic(project=True, projection_set=project)
    algorithm = GradientDescent(model.stage(), model)
    with pytest.raises(error, match="Projection"):
        algorithm.step(0)


def test_the_run_reports_its_parts():
    model = Quadratic(project=True, projection_set=lambda value: value)
    algorithm = GradientDescent(model.stage(), model)
    assert algorithm.describe() == "GradientDescent[sgd] + Projector(callable)"
    plain = Quadratic()
    assert GradientDescent(plain.stage(), plain).describe() == "GradientDescent[sgd]"

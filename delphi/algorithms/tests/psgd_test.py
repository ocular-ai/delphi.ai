# Author: pstefanou12@
"""Projection timing, measurements and invalid projector outputs."""

import pytest
import torch as ch

from delphi.algorithms.psgd import PSGD
from delphi.algorithms.tests.quadratic import Quadratic
from delphi.base.errors import InvalidArgumentTypeError, InvalidArgumentValueError


def test_projection_follows_committed_updates_only():
    calls = []

    def project(value):
        calls.append(value.item())
        return value.clamp_(max=1)

    model = Quadratic(projection_set=project, lr=0.25, accumulate_grad_batches=2)
    algorithm = PSGD(model.stage(), model)
    algorithm.step(0)
    assert calls == []
    algorithm.step(0)
    assert calls == [1.5]
    assert model.weight.item() == 1
    assert algorithm.run_metrics()["projections"] == 1
    assert algorithm.run_metrics()["projection_distance"] == 0.5


@pytest.mark.parametrize("disabled,warm", [(True, False), (False, True)])
def test_projection_can_be_skipped(disabled, warm):
    model = Quadratic(
        project=not disabled,
        projection_set=lambda value: pytest.fail("unexpected projection"),
    )
    algorithm = PSGD(model.stage(warm_start=warm), model)
    algorithm.step(0)
    assert algorithm.run_metrics()["projections"] == 0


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
    model = Quadratic(projection_set=project)
    algorithm = PSGD(model.stage(), model)
    with pytest.raises(error, match="Projection"):
        algorithm.step(0)

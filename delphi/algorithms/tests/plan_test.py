# Author: pstefanou12@
"""Procedure resolution happens before any batch is consumed."""

import pytest

from delphi.algorithms.gradient_descent import GradientDescent
from delphi.algorithms.plan import TrainingPlan
from delphi.algorithms.progressive_sublevel import ProgressiveSublevel
from delphi.algorithms.psgd import PSGD
from delphi.algorithms.tests.quadratic import Quadratic


@pytest.mark.parametrize(
    "name,expected",
    [
        ("gradient_descent", GradientDescent),
        ("psgd", PSGD),
        ("progressive_sublevel", ProgressiveSublevel),
    ],
)
def test_plan_selects_the_procedure_independently_of_optimizer(name, expected):
    model = Quadratic(algorithm=name, optimizer="adam")
    plan = TrainingPlan(model)
    assert plan.algorithm is expected
    assert plan.main.optimizer.name == "adam"
    assert plan.main is not model.hyperparameters


@pytest.mark.parametrize("optimizer", ["newton", "lbfgs"])
@pytest.mark.parametrize("options", [{"use_amp": True}, {"accumulate_grad_batches": 2}])
def test_closure_conflicts_are_rejected_in_the_config(optimizer, options):
    with pytest.raises(ValueError, match="closures"):
        Quadratic(optimizer=optimizer, **options)


@pytest.mark.parametrize(
    "settings", [{"iterations": None}, {"iterations": 1, "epochs": 1}]
)
def test_a_plan_requires_one_hard_budget(settings):
    with pytest.raises(ValueError, match="budget"):
        TrainingPlan(Quadratic(**settings))

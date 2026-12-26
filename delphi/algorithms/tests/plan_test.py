# Author: pstefanou12@
"""Procedure resolution happens before any batch is consumed."""

import pytest

from delphi.algorithms import gradient_descent, plan
from delphi.algorithms.tests import quadratic
from delphi.utils import constants


def test_plan_runs_gradient_descent_and_a_policy_per_procedure():
    model = quadratic.Quadratic(optimizer=constants.OptimizerType.ADAM)
    training_plan = plan.TrainingPlan(model)
    assert training_plan.algorithm is gradient_descent.GradientDescent
    assert training_plan.main.optimizer.name == constants.OptimizerType.ADAM
    assert training_plan.main is not model.hp
    assert training_plan.phase_policy() is not training_plan.phase_policy()


@pytest.mark.parametrize(
    "settings", [{"iterations": None}, {"iterations": 1, "epochs": 1}]
)
def test_a_plan_requires_one_hard_budget(settings):
    with pytest.raises(ValueError, match="budget"):
        plan.TrainingPlan(quadratic.Quadratic(**settings))

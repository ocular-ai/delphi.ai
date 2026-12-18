# Author: pstefanou12@
"""Optimization reports for procedures without projection or an optimizer."""

from delphi.algorithms import base, summary
from delphi.algorithms.plan import TrainingPlan
from delphi.algorithms.tests.quadratic import Quadratic
import delphi.trainer
import delphi.training


def test_recorded_procedure_overrides_unused_config_defaults():
    class Counter(base.Algorithm):
        def step(self, batch: object) -> delphi.training.StepResult:
            return delphi.training.StepResult(updates={"counter": 1})

    plan = TrainingPlan(Quadratic(), algorithm=Counter)
    procedure = delphi.trainer.Trainer(plan).train_model(None, None)
    rows = dict(summary.optimization(procedure))
    assert rows["algorithm"] == "Counter"
    assert rows["final train loss"] == "n/a"
    assert "optimizer" not in rows
    assert "projections" not in rows

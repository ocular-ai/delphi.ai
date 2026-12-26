# Author: pstefanou12@
"""Optimization reports for procedures without projection or an optimizer."""

from typing import Optional

from delphi import trainer, training
from delphi.algorithms import base, plan, summary
from delphi.algorithms.tests import quadratic


def test_recorded_procedure_overrides_unused_config_defaults():
    class Counter(base.Algorithm):
        def step(self, batch: Optional[training.Batch]) -> training.StepResult:
            return training.StepResult(updates={"counter": 1})

    training_plan = plan.TrainingPlan(quadratic.Quadratic(), algorithm=Counter)
    procedure = trainer.Trainer(training_plan).run(None, None)
    rows = dict(summary.optimization(procedure, Counter))
    assert rows["algorithm"] == "Counter"
    assert rows["final train loss"] == "n/a"
    assert "optimizer" not in rows
    assert "projections" not in rows


def test_an_algorithm_appends_its_own_rows_to_the_shared_ones():
    class Counter(base.Algorithm):
        def step(self, batch: Optional[training.Batch]) -> training.StepResult:
            return training.StepResult(updates={"counter": 1})

        @classmethod
        def summary_rows(cls, procedure):
            return [("counts", str(procedure.final.updates["counter"]))]

    training_plan = plan.TrainingPlan(quadratic.Quadratic(), algorithm=Counter)
    procedure = trainer.Trainer(training_plan).run(None, None)
    rows = summary.optimization(procedure, Counter)
    assert rows[0] == ("algorithm", "Counter")
    assert rows[-1] == ("counts", "5")

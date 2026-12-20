# Author: pstefanou12@
"""The trainer's phase loop with a scripted phase policy."""

from typing import Optional

import torch as ch
import torch.utils.data

from delphi import trainer as trainer_lib
from delphi.algorithms import convergence
from delphi.algorithms import plan as plan_lib
from delphi.algorithms.tests import quadratic
from delphi.projection_sets import projection_set
from delphi.utils import constants


class Scripted:
    """A policy that meets a criterion on a chosen phase, and logs its calls."""

    name = "Scripted"

    def __init__(self, converge_on: Optional[int], settle_on: Optional[int] = None):
        self.converge_on = converge_on
        self.settle_on = settle_on
        self.evaluated = 0
        self.prepared = 0

    def evaluate(self, run):
        self.evaluated += 1
        if self.evaluated != self.converge_on:
            return None
        return convergence.Convergence(
            converged=True,
            criterion=constants.ProcedureStop.ABSOLUTE,  # type: ignore[arg-type]
            value=0.0,
            tolerance=1.0,
            steps=run.iterations,
        )

    def settled(self, run):
        return "scripted stop" if self.evaluated == self.settle_on else None

    def prepare_next(self):
        self.prepared += 1


def _fit(policy: Scripted, **settings):
    model = quadratic.Quadratic(**settings)
    model.criterion = lambda pred, targ: (pred - targ).square().mean()
    plan = plan_lib.TrainingPlan(model)
    plan.phase_policy = lambda: policy  # type: ignore[method-assign]
    loader: torch.utils.data.DataLoader = torch.utils.data.DataLoader(
        ch.zeros(4, 1),  # type: ignore[arg-type]
        batch_size=2,
    )
    trainer = trainer_lib.Trainer(plan)
    return trainer, trainer.run(loader, loader)


def test_the_phase_that_reaches_the_cap_is_evaluated_and_recorded():
    policy = Scripted(converge_on=2)
    _, procedure = _fit(policy, max_phases=2)
    assert len(procedure.phases) == 2
    assert policy.evaluated == 2
    assert procedure.stop_reason == constants.ProcedureStop.ABSOLUTE
    assert procedure.phase_convergence is not None
    assert procedure.converged
    assert policy.prepared == 1


def test_the_cap_without_a_criterion_is_not_convergence():
    policy = Scripted(converge_on=None)
    _, procedure = _fit(policy, max_phases=2)
    assert procedure.stop_reason == constants.ProcedureStop.PHASE_LIMIT
    assert procedure.phase_convergence is None
    assert not procedure.converged
    assert policy.evaluated == 2
    # The problem changes only between phases, never after the last.
    assert policy.prepared == 1


def test_a_settled_policy_ends_the_phases_without_preparing():
    policy = Scripted(converge_on=None, settle_on=3)
    _, procedure = _fit(policy)
    assert len(procedure.phases) == 3
    assert procedure.stop_reason == "scripted stop"
    assert policy.prepared == 2


def test_the_run_names_its_update_rule_projector_and_policy():
    policy = Scripted(converge_on=1)
    anchor = ch.tensor([2.0])
    trainer, procedure = _fit(
        policy,
        project=True,
        projection_set=projection_set.Unconstrained(anchor, radius=1.0),
    )
    assert procedure.final.algorithm == (
        "GradientDescent[sgd] + Projector(unconstrained) + Scripted"
    )
    assert trainer.phase_policy is policy

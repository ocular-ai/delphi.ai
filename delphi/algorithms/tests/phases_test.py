# Author: pstefanou12@
"""Phase policies on synthetic run records."""

from types import SimpleNamespace
from typing import Optional

import pytest
import torch as ch

from delphi.algorithms import phases
from delphi.base.errors import InvalidArgumentValueError
from delphi.training import RunResult
from delphi.utils import constants


def _run(
    best: Optional[float], projections: int = 1, enabled: bool = True
) -> RunResult:
    losses = ch.tensor([] if best is None else [best])
    return RunResult(
        stage=constants.StageKind.PHASE,
        phase=1,
        algorithm="test",
        config=SimpleNamespace(),  # type: ignore[arg-type]
        param_history=ch.empty(0),
        train_losses=losses,
        val_losses=losses,
        grad_norms=ch.empty(0),
        best_index=None if best is None else 0,
        best_params=None,
        final_params=None,
        ema_sum=None,
        ema_steps=0,
        iterations=7,
        epochs=1,
        seconds=0.0,
        metrics={"projections": projections, "projection_enabled": enabled},
    )


def _policy(radius: Optional[float] = 1.0, fixed: bool = False, **options):
    target = SimpleNamespace(radius=radius, fixed_radius=fixed)
    return phases.WideningSublevel(target, **options), target  # type: ignore[arg-type]


def test_single_phase_trains_once():
    policy = phases.SinglePhase()
    run = _run(1.0)
    assert policy.evaluate(run) is None
    assert policy.settled(run) == constants.ProcedureStop.SINGLE


@pytest.mark.parametrize(
    "tolerances,loss,criterion,converged,value",
    [
        (
            phases.Tolerances(absolute=0.01),
            10.005,
            constants.ProcedureStop.ABSOLUTE,
            True,
            0.005,
        ),
        (
            phases.Tolerances(relative=0.02),
            9.9,
            constants.ProcedureStop.RELATIVE,
            True,
            0.01,
        ),
        (
            phases.Tolerances(increase=1.0),
            12.0,
            constants.ProcedureStop.INCREASE,
            False,
            2.0,
        ),
    ],
)
def test_each_tolerance_ends_the_phases(tolerances, loss, criterion, converged, value):
    policy, _ = _policy(tolerances=tolerances)
    assert policy.evaluate(_run(10.0)) is None
    met = policy.evaluate(_run(loss))
    assert met is not None
    assert met.criterion == criterion
    assert met.converged is converged
    assert met.value == pytest.approx(value, rel=1e-3)
    assert met.steps == 7


@pytest.mark.parametrize("loss", [9.0, 10.5])
def test_a_change_inside_no_tolerance_continues(loss):
    tolerances = phases.Tolerances(absolute=0.1, relative=0.01, increase=1.0)
    policy, _ = _policy(tolerances=tolerances)
    policy.evaluate(_run(10.0))
    assert policy.evaluate(_run(loss)) is None


def test_a_phase_without_a_best_loss_is_not_compared():
    policy, _ = _policy(tolerances=phases.Tolerances(absolute=1.0))
    policy.evaluate(_run(None))
    assert policy.evaluate(_run(1.0)) is None


@pytest.mark.parametrize(
    "options,run,reason",
    [
        ({}, _run(1.0, enabled=False), constants.ProcedureStop.INACTIVE),
        ({"builtin": False}, _run(1.0), constants.ProcedureStop.FIXED),
        ({}, _run(1.0, projections=0), constants.ProcedureStop.INACTIVE),
        ({"max_radius": 1.0}, _run(1.0), constants.ProcedureStop.RADIUS_LIMIT),
    ],
)
def test_the_policy_settles_when_widening_cannot_help(options, run, reason):
    policy, _ = _policy(**options)
    assert policy.settled(run) == reason


def test_a_known_radius_settles_under_auto_only():
    run = _run(1.0)
    auto, _ = _policy(fixed=True)
    assert auto.settled(run) == constants.ProcedureStop.FIXED
    geometric, _ = _policy(fixed=True, schedule="geometric")
    assert geometric.settled(run) is None


def test_unmoved_parameters_do_not_settle_an_explicit_schedule():
    policy, _ = _policy(schedule="additive")
    assert policy.settled(_run(1.0, projections=0)) is None


def test_a_stalled_set_is_not_evaluated():
    policy, _ = _policy(tolerances=phases.Tolerances(absolute=1.0), builtin=False)
    policy.evaluate(_run(10.0))
    assert policy.evaluate(_run(10.0)) is None


@pytest.mark.parametrize(
    "schedule,radius,expected",
    [("additive", 2.0, 3.0), ("geometric", 2.0, 3.0), ("auto", 2.0, 3.0)],
)
def test_the_schedules_widen_the_radius(schedule, radius, expected):
    policy, target = _policy(radius=radius, schedule=schedule, rate=1.5)
    policy.prepare_next()
    assert target.radius == expected


def test_additive_and_geometric_differ_and_the_limit_caps_them():
    additive, target = _policy(radius=4.0, schedule="additive", rate=2.0)
    additive.prepare_next()
    assert target.radius == 5.0
    geometric, target = _policy(radius=4.0, schedule="geometric", rate=2.0)
    geometric.prepare_next()
    assert target.radius == 8.0
    capped, target = _policy(radius=4.0, schedule="geometric", rate=2.0, max_radius=6)
    capped.prepare_next()
    assert target.radius == 6.0


def test_geometric_widening_needs_a_positive_radius():
    policy, _ = _policy(radius=0.0, schedule="geometric")
    with pytest.raises(InvalidArgumentValueError, match="positive radius"):
        policy.prepare_next()


def test_a_model_supplies_its_own_policy():
    policy = phases.SinglePhase()
    target = SimpleNamespace(make_phase_policy=lambda: policy)
    assert phases.from_config(SimpleNamespace(), target) is policy

# Author: pstefanou12@
"""Procedure resolution happens before any batch is consumed."""

import pytest

from delphi.algorithms import gradient_descent, phases
from delphi.algorithms import plan as plan_lib
from delphi.algorithms.tests import quadratic
from delphi.configs import base
from delphi.configs.distributions.truncated import (
    exponential_family,
    multivariate_normal,
)
from delphi.utils import constants

_ALGORITHM = constants.AlgorithmType
_POLICY = constants.PhasePolicyType


def test_plan_runs_gradient_descent_and_a_policy_per_procedure():
    model = quadratic.Quadratic(optimizer=constants.OptimizerType.ADAM)
    plan = plan_lib.TrainingPlan(model)
    assert plan.algorithm is gradient_descent.GradientDescent
    assert plan.main.optimizer.name == constants.OptimizerType.ADAM
    assert plan.main is not model.hp
    assert plan.phase_policy() is not plan.phase_policy()


@pytest.mark.parametrize(
    "legacy,project,policy",
    [
        ({"algorithm": _ALGORITHM.GRADIENT}, False, _POLICY.SINGLE),
        (
            {"algorithm": _ALGORITHM.PROJECTED, "projection_schedule": "fixed"},
            True,
            _POLICY.SINGLE,
        ),
        ({"algorithm": _ALGORITHM.PROJECTED}, True, _POLICY.WIDENING_SUBLEVEL),
        ({"algorithm": _ALGORITHM.SUBLEVEL}, True, _POLICY.WIDENING_SUBLEVEL),
        (
            {"algorithm": _ALGORITHM.SUBLEVEL, "projection_schedule": "fixed"},
            True,
            _POLICY.SINGLE,
        ),
    ],
)
def test_the_legacy_algorithm_translates_with_a_warning(legacy, project, policy):
    with pytest.warns(DeprecationWarning):
        model = quadratic.Quadratic(project=True, **legacy)
    config = model.hp
    assert config.project is project
    assert config.phases.name == policy
    assert config.algorithm is None
    assert config.projection_schedule is None


@pytest.mark.parametrize("schedule", list(constants.WideningSchedule))
@pytest.mark.parametrize(
    "algorithm,tolerance",
    [(_ALGORITHM.PROJECTED, None), (_ALGORITHM.SUBLEVEL, 1e-3)],
)
def test_the_legacy_schedule_selects_the_widening_schedule(
    schedule, algorithm, tolerance
):
    with pytest.warns(DeprecationWarning):
        model = quadratic.Quadratic(algorithm=algorithm, projection_schedule=schedule)
    options = model.hp.phases
    assert options.schedule == schedule
    policy = plan_lib.TrainingPlan(model).phase_policy()
    assert isinstance(policy, phases.WideningSublevel)
    assert policy._tolerances.absolute == tolerance  # pylint: disable=protected-access


def test_a_phases_section_replaces_the_legacy_fields():
    model = quadratic.Quadratic(
        phases={
            "name": _POLICY.WIDENING_SUBLEVEL,
            "schedule": constants.WideningSchedule.GEOMETRIC,
        }
    )
    assert model.hp.phases.schedule == constants.WideningSchedule.GEOMETRIC
    with pytest.raises(ValueError, match="not both"):
        quadratic.Quadratic(
            phases={"name": _POLICY.SINGLE}, projection_schedule="additive"
        )
    with pytest.raises(ValueError, match="name"):
        quadratic.Quadratic(phases={"name": "unknown"})


def test_a_phases_section_fills_unset_fields_from_the_config():
    model = quadratic.Quadratic(
        phases={"name": _POLICY.WIDENING_SUBLEVEL, "relative_loss_tol": None},
        phase_loss_tol=0.5,
        max_radius=9.0,
    )
    policy = plan_lib.TrainingPlan(model).phase_policy()
    assert policy._max_radius == 9.0  # pylint: disable=protected-access
    assert policy._tolerances == phases.Tolerances(  # pylint: disable=protected-access
        absolute=0.5, relative=None, increase=None
    )


def test_the_exponential_family_default_widens_and_psgd_trains_once():
    default = exponential_family.TruncatedExponentialFamilyDistributionConfig()
    assert default.phases.name == _POLICY.WIDENING_SUBLEVEL
    with pytest.warns(DeprecationWarning):
        fixed = exponential_family.TruncatedExponentialFamilyDistributionConfig(
            algorithm=_ALGORITHM.PROJECTED
        )
    assert fixed.phases.name == _POLICY.SINGLE
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="widening"):
        exponential_family.TruncatedExponentialFamilyDistributionConfig(
            algorithm=_ALGORITHM.PROJECTED, projection_schedule="additive"
        )


@pytest.mark.parametrize("optimizer", ["newton", "lbfgs"])
@pytest.mark.parametrize("options", [{"use_amp": True}, {"accumulate_grad_batches": 2}])
def test_closure_conflicts_are_rejected_in_the_config(optimizer, options):
    with pytest.raises(ValueError, match="closures"):
        quadratic.Quadratic(optimizer=optimizer, **options)


@pytest.mark.parametrize(
    "settings", [{"iterations": None}, {"iterations": 1, "epochs": 1}]
)
def test_a_plan_requires_one_hard_budget(settings):
    with pytest.raises(ValueError, match="budget"):
        plan_lib.TrainingPlan(quadratic.Quadratic(**settings))


def test_a_legacy_phase_choice_survives_conversion_to_another_config():
    with pytest.warns(DeprecationWarning):
        given = exponential_family.TruncatedExponentialFamilyDistributionConfig(
            algorithm=_ALGORITHM.PROJECTED
        )
    converted = base.resolve(
        multivariate_normal.TruncatedMultivariateNormalConfig, given
    )
    assert converted.phases.name == _POLICY.SINGLE

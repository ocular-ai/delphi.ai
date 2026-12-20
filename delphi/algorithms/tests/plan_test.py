# Author: pstefanou12@
"""Procedure resolution happens before any batch is consumed."""

import pytest

from delphi.algorithms import phases
from delphi.algorithms.gradient_descent import GradientDescent
from delphi.algorithms.plan import TrainingPlan
from delphi.algorithms.tests.quadratic import Quadratic
from delphi.configs.distributions.truncated import exponential_family


def test_plan_runs_gradient_descent_and_a_policy_per_procedure():
    model = Quadratic(optimizer="adam")
    plan = TrainingPlan(model)
    assert plan.algorithm is GradientDescent
    assert plan.main.optimizer.name == "adam"
    assert plan.main is not model.hyperparameters
    assert plan.phase_policy() is not plan.phase_policy()


@pytest.mark.parametrize(
    "legacy,project,policy",
    [
        ({"algorithm": "gradient_descent"}, False, "single"),
        ({"algorithm": "psgd", "projection_schedule": "fixed"}, True, "single"),
        ({"algorithm": "psgd"}, True, "widening_sublevel"),
        ({"algorithm": "progressive_sublevel"}, True, "widening_sublevel"),
        (
            {"algorithm": "progressive_sublevel", "projection_schedule": "fixed"},
            True,
            "single",
        ),
    ],
)
def test_the_legacy_algorithm_translates_with_a_warning(legacy, project, policy):
    with pytest.warns(DeprecationWarning):
        model = Quadratic(project=True, **legacy)
    config = model.hyperparameters
    assert config.project is project
    assert config.phases.name == policy
    assert config.algorithm is None
    assert config.projection_schedule is None


@pytest.mark.parametrize("schedule", ["additive", "geometric", "auto"])
@pytest.mark.parametrize(
    "algorithm,tolerance", [("psgd", None), ("progressive_sublevel", 1e-3)]
)
def test_the_legacy_schedule_selects_the_widening_schedule(
    schedule, algorithm, tolerance
):
    with pytest.warns(DeprecationWarning):
        model = Quadratic(algorithm=algorithm, projection_schedule=schedule)
    options = model.hyperparameters.phases
    assert options.schedule == schedule
    policy = TrainingPlan(model).phase_policy()
    assert isinstance(policy, phases.WideningSublevel)
    assert policy._tolerances.absolute == tolerance  # pylint: disable=protected-access


def test_a_phases_section_replaces_the_legacy_fields():
    model = Quadratic(phases={"name": "widening_sublevel", "schedule": "geometric"})
    assert model.hyperparameters.phases.schedule == "geometric"
    with pytest.raises(ValueError, match="not both"):
        Quadratic(phases={"name": "single"}, projection_schedule="additive")
    with pytest.raises(ValueError, match="name"):
        Quadratic(phases={"name": "unknown"})


def test_a_phases_section_fills_unset_fields_from_the_config():
    model = Quadratic(
        phases={"name": "widening_sublevel", "relative_loss_tol": None},
        phase_loss_tol=0.5,
        max_radius=9.0,
    )
    policy = TrainingPlan(model).phase_policy()
    assert policy._max_radius == 9.0  # pylint: disable=protected-access
    assert policy._tolerances == phases.Tolerances(  # pylint: disable=protected-access
        absolute=0.5, relative=None, increase=None
    )


def test_the_exponential_family_default_widens_and_psgd_trains_once():
    default = exponential_family.TruncatedExponentialFamilyDistributionConfig()
    assert default.phases.name == "widening_sublevel"
    with pytest.warns(DeprecationWarning):
        fixed = exponential_family.TruncatedExponentialFamilyDistributionConfig(
            algorithm="psgd"
        )
    assert fixed.phases.name == "single"
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="widening"):
        exponential_family.TruncatedExponentialFamilyDistributionConfig(
            algorithm="psgd", projection_schedule="additive"
        )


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

# Author: pstefanou12@
"""Projection and phase behavior across real estimator fits."""

import pytest
import torch as ch
from torch.distributions import constraints

from delphi import training
from delphi.algorithms import phases, widening_sublevel
from delphi.base import errors
from delphi.distributions.truncated import (
    known_truncated_multivariate_normal,
    truncated_exponential,
)
from delphi.projection_sets import projection_set
from delphi.utils import constants


def _fit(**settings):
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > 0,
        alpha=0.75,
        hyperparameters={
            "iterations": 4,
            "num_samples": 100,
            "batch_size": 10,
            "optimizer": {"name": "sgd", "lr": 0.01, "scheduler": None},
            **settings,
        },
        generator=ch.Generator().manual_seed(7),
    )
    return model.fit(ch.linspace(0.1, 2.0, 200)[:, None])


def test_projection_runs_once_per_update_and_skips_the_warm_start():
    calls = []

    def project(theta):
        calls.append(theta.clone())
        return theta.clone()

    model = _fit(
        projection_set=project,
        warm_start_iterations=2,
        accumulate_grad_batches=2,
    )
    assert model.procedure.warm_start.updates == {"optimizer": 1}
    assert model.procedure.final.updates == {"optimizer": 2}
    assert len(calls) == 2
    assert model.procedure.final.metrics["projections"] == 0
    assert model.procedure.final.param_history.size(0) == 2
    assert "final radius" in model.summary()


def test_disabled_projection_preserves_parameter_domain():
    def forbidden(_):
        pytest.fail("project=False must skip the supplied function")

    model = _fit(
        project=False,
        projection_set=forbidden,
        optimizer={"name": "sgd", "lr": 500.0, "scheduler": None},
    )
    assert model.theta.item() < 0
    assert model.projection_set is None
    assert model.procedure.final.metrics["projections"] == 0


def test_newton_projects_a_joint_gaussian_without_breaking_its_domain():
    calls = []

    def project(theta):
        calls.append(theta.shape)
        return theta.abs()

    generator = ch.Generator().manual_seed(5)
    model = known_truncated_multivariate_normal.KnownTruncationMultivariateNormal(
        lambda z: z[:, 0] > 0,
        hyperparameters={
            "optimizer": "newton",
            "iterations": 1,
            "projection_set": project,
        },
        generator=generator,
    )
    model.fit(ch.randn(200, 2, generator=generator).abs())
    assert calls == [(5,)]
    assert model.procedure.final.metrics["projections"] == 1
    assert constraints.positive_definite.check(model.final_covariance_matrix_)


def test_a_supplied_set_keeps_its_radius():
    class Constant(projection_set.ProjectionSet):
        def contains(self, weight):
            return bool(ch.equal(self.anchor, weight))

        def project(self, weight):
            return self.anchor.to(weight)

    choice = Constant(ch.tensor([-2.0]), radius=4.0)
    model = _fit(projection_set=choice)
    assert model.theta.item() == -2.0
    assert model.procedure.series("radius") == [4.0]
    assert model.procedure.final.metrics["projections"] == 4


@pytest.mark.parametrize("project", [lambda x: x.expand(2), lambda x: x * ch.nan])
def test_bad_custom_projection_is_rejected(project):
    with pytest.raises(errors.InvalidArgumentValueError, match="Projection"):
        _fit(projection_set=project)


def test_additive_phases_can_converge_after_the_inner_iteration_limit():
    model = _fit(
        phases={
            "name": "widening_sublevel",
            "schedule": "additive",
            "loss_tol": 100.0,
        },
        min_radius=0.5,
        max_phases=4,
    )
    assert isinstance(model.trainer.phase_policy, widening_sublevel.WideningSublevel)
    assert model.procedure.series("radius") == [0.5, 1.5]
    assert model.procedure.iterations == 8
    assert model.procedure.final.limit == training.Limit.ITERATIONS
    assert model.procedure.stop_reason == "phase_loss_converged"
    assert model.converged_


def test_expanding_schedule_ends_at_cap_without_claiming_convergence():
    model = _fit(
        phases={
            "name": "widening_sublevel",
            "schedule": "geometric",
            "rate": 2.0,
            "max_radius": 2.5,
            "loss_tol": None,
        },
        min_radius=1.0,
    )
    assert model.procedure.series("radius") == [1.0, 2.0, 2.5]
    assert model.procedure.stop_reason == "max_radius"
    assert not model.converged_


def test_the_single_phase_policy_keeps_one_fixed_set():
    model = _fit(phases="single")
    assert model.procedure.final.config.phases.name == "single"
    assert isinstance(model.trainer.phase_policy, phases.SinglePhase)
    assert len(model.procedure.phases) == 1
    assert model.procedure.stop_reason == constants.ProcedureStop.SINGLE

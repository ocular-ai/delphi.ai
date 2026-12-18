# Author: pstefanou12@
"""Projection and phase behavior across real estimator fits."""

import pytest
import torch as ch

from delphi.algorithms import progressive_sublevel
from delphi.base import errors
from delphi.distributions.truncated import (
    known_truncated_multivariate_normal,
    truncated_exponential,
)
from delphi.oracle import Identity
from delphi.projection_sets import projection_set
from delphi.stats.truncated import truncated_linear_regression
from delphi.utils import constants


def _fit(**settings):
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > 0,
        alpha=0.75,
        hyperparameters={
            "iterations": 4,
            "num_samples": 100,
            "batch_size": 10,
            "scheduler": None,
            "optimizer": "sgd",
            "lr": 0.01,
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

    model = _fit(project=False, projection_set=forbidden, lr=500.0)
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
    assert ch.distributions.constraints.positive_definite.check(
        model.final_covariance_matrix_
    )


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
        projection_set="sublevel",
        projection_schedule="additive",
        min_radius=0.5,
        phase_loss_tol=100.0,
        max_phases=4,
    )
    assert isinstance(model.trainer.algorithm, progressive_sublevel.ProgressiveSublevel)
    assert model.procedure.series("radius") == [0.5, 1.5]
    assert model.procedure.iterations == 8
    assert model.procedure.final.stop_reason == constants.StopReason.MAX_ITERATIONS
    assert model.procedure.stop_reason == "phase_loss_converged"
    assert model.converged_


def test_expanding_schedule_ends_at_cap_without_claiming_convergence():
    model = _fit(
        projection_schedule="geometric",
        rate=2.0,
        min_radius=1.0,
        max_radius=2.5,
        phase_loss_tol=None,
    )
    assert model.procedure.series("radius") == [1.0, 2.0, 2.5]
    assert model.procedure.stop_reason == "max_radius"
    assert not model.converged_


def _fit_regression(projection, noise_var=None):
    model = truncated_linear_regression.TruncatedLinearRegression(
        Identity(),
        noise_var=noise_var,
        generator=ch.Generator().manual_seed(2),
        hyperparameters={
            "projection_set": projection,
            "iterations": 2,
            "epochs": None,
            "newton_steps": 0,
            "scheduler": None,
            "num_samples": 40,
            "min_accepted": 10,
        },
    )
    x = ch.linspace(-1.0, 1.0, 80)[:, None]
    y = x + ch.randn(80, 1, generator=ch.Generator().manual_seed(2))
    return model.fit(x, y)


@pytest.mark.parametrize(("variance", "rows"), [(1.0, 2), (None, 3)])
def test_regression_projects_the_initial_weight_and_each_update(variance, rows):
    shapes = []

    def project(weight):
        shapes.append(weight.shape)
        return weight

    model = _fit_regression(project, variance)
    assert model.procedure.final.updates == {"optimizer": 2}
    assert shapes == [(rows, 1)] * 3


def test_custom_regression_projection_cannot_zero_learned_precision():
    with pytest.raises(errors.EstimationError, match="positive precision"):
        _fit_regression(ch.zeros_like)

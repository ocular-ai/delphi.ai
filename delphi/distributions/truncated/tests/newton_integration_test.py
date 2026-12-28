# Author: pstefanou12@
"""Tests for the step rule shared by the truncated exponential families."""

import math

import pytest
import torch as ch
from torch import distributions

from delphi.algorithms import convergence
from delphi.distributions.truncated import (
    known_truncated_multivariate_normal,
    losses,
    truncated_exponential,
    unknown_truncated_multivariate_normal,
    unknown_truncated_multivariate_normal_known_covariance,
)


def test_the_sublevel_set_takes_its_bisections_from_the_config():
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > 0.0,
        hyperparameters={"projection_bisections": 7, "iterations": 1},
        generator=ch.Generator().manual_seed(0),
    )
    model.fit(distributions.Exponential(1.0).sample([200, 1]))
    assert model.projection_set is not None
    assert model.projection_set.bisection_steps == 7


def test_a_newton_step_keeps_the_domain():
    ch.manual_seed(0)
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > 0.0,
        hyperparameters={"optimizer": "newton"},
        generator=ch.Generator().manual_seed(0),
    )
    model.fit(distributions.Exponential(1.0).sample([1000, 1]))
    optimizer = model.optimizer
    # A tiny curvature makes the step from rate 5 overshoot past rate 0.
    optimizer.hessian = lambda flat: ch.full((1, 1), 1e-9, dtype=flat.dtype)
    with ch.no_grad():
        model.theta.fill_(-5.0)
    batch = next(iter(model.train_loader_))

    def closure() -> ch.Tensor:
        optimizer.zero_grad()
        loss = model.compute_loss(batch).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    assert -5.0 < model.theta.item() < 0.0


def test_a_newton_fit_records_how_it_converged():
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > 0.0,
        hyperparameters={"optimizer": "newton"},
        generator=ch.Generator().manual_seed(0),
    )
    ch.manual_seed(0)
    model.fit(distributions.Exponential(1.0).sample([1000, 1]))
    reason = model.procedure.final.convergence
    assert isinstance(reason, convergence.Convergence) and reason.converged
    assert reason.value <= reason.tolerance
    assert str(reason) in model.summary()


@pytest.mark.parametrize("dims", [1, 3])
def test_a_newton_fit_converges_on_the_boundary_of_its_projection_set(dims):
    sample = 1.0 + ch.empty(5000, dims).exponential_(
        generator=ch.Generator().manual_seed(0)
    )
    model = truncated_exponential.TruncatedExponential(
        lambda z: (z > 1.0).all(dim=1),
        hyperparameters={
            "optimizer": "newton",
            "min_radius": 0.01,
            "max_phases": 1,
        },
        generator=ch.Generator().manual_seed(0),
    )
    model.fit(sample)
    final = model.procedure.final
    assert final.metrics["projections"] > 0
    assert final.convergence is not None and final.convergence.converged


def _fit_exponential(
    optimizer: str, iterations: int
) -> truncated_exponential.TruncatedExponential:
    """Fit 200 rows from 100 draws a step, which Newton may grow to 400."""
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > 0.0,
        hyperparameters={
            "optimizer": optimizer,
            "iterations": iterations,
            "num_samples": 100,
            "max_draws": 2.5,
        },
        generator=ch.Generator().manual_seed(0),
    )
    rows = ch.empty(200, 1).exponential_(generator=ch.Generator().manual_seed(1))
    return model.fit(rows)


def test_a_resumed_fit_keeps_the_draws_it_had_grown():
    """Restarting at the first count would change every later estimate."""
    saved = _fit_exponential("newton", iterations=5).training_state()
    resumed = _fit_exponential("newton", iterations=1)
    assert saved["draws"] > resumed.training_state()["draws"]
    resumed.load_training_state(saved)
    assert resumed.criterion_params[4] == saved["draws"]
    assert resumed.training_state() == saved


def test_an_optimizer_without_a_decrement_never_grows_the_draws():
    state = _fit_exponential("sgd", iterations=5).training_state()
    assert state == {"draws": 100, "last_decrement": math.inf}


def test_newton_curvature_draws_do_not_change_the_gradient_budget(monkeypatch):
    samples = ch.randn(200, 4, generator=ch.Generator().manual_seed(0))
    model = known_truncated_multivariate_normal.KnownTruncationMultivariateNormal(
        lambda rows: rows[:, 0] > -100.0,
        alpha=0.99,
        hyperparameters={
            "iterations": 1,
            "optimizer": "newton",
            "num_samples": 5,
            "precondition": True,
        },
        generator=ch.Generator().manual_seed(2),
    )
    original = losses.TruncatedExponentialFamilyDistributionNLL.hessian
    budgets = []

    def record(*args):
        budgets.append(args[-1])
        return original(*args)

    monkeypatch.setattr(
        losses.TruncatedExponentialFamilyDistributionNLL,
        "hessian",
        staticmethod(record),
    )
    model.fit(samples)
    assert budgets == [28]
    assert model.criterion_params[4] == 5
    assert model._preconditioner is None  # pylint: disable=protected-access
    assert ch.isfinite(model.theta).all()


def test_newton_recovers_the_conditional_mle_on_the_training_split():
    cutoff = 1.5
    samples = cutoff + ch.empty(3000, 1).exponential_(
        generator=ch.Generator().manual_seed(31)
    )
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > cutoff,
        alpha=0.2,
        hyperparameters={"optimizer": "newton"},
        generator=ch.Generator().manual_seed(7),
    )
    model.fit(samples)
    # Above a fixed cut, excesses have the same exponential rate.
    mle = 1 / (model.train_loader_.dataset.S - cutoff).mean(0)
    ch.testing.assert_close(model.avg_rate_, mle, rtol=0.03, atol=0.0)
    status = model.procedure.final.convergence
    assert isinstance(status, convergence.Convergence) and status.converged


@pytest.mark.parametrize(
    "build",
    [
        unknown_truncated_multivariate_normal.UnknownTruncationMultivariateNormal,
        lambda **options: (
            unknown_truncated_multivariate_normal_known_covariance.UnknownTruncationMultivariateNormalKnownCovariance(
                ch.eye(2), **options
            )
        ),
    ],
    ids=["unknown_covariance", "known_covariance"],
)
def test_newton_and_lbfgs_agree_under_unknown_truncation(build):
    """The objective is convex and has no draws, so both reach one minimum."""
    draws = ch.randn(6000, 2, generator=ch.Generator().manual_seed(0))
    samples = draws[draws.sum(1) > 0.0]

    def fit(optimizer):
        model = build(
            hyperparameters={"optimizer": optimizer, "max_terms": 30},
            generator=ch.Generator().manual_seed(1),
        )
        return model.fit(samples)

    solved = fit("newton")
    assert solved.converged_
    ch.testing.assert_close(
        solved.avg_params, fit("lbfgs").final_params, rtol=0.0, atol=0.01
    )

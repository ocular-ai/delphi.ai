# Author: pstefanou12@
"""Tests for the step rule shared by the truncated exponential families."""

import types

import pytest
import torch as ch
import torch.distributions
import torch.nn

from delphi.distributions.truncated import (
    known_truncated_multivariate_normal,
    losses,
    truncated_exponential,
)
from delphi.optim import convergence


def test_the_domain_set_takes_its_bisections_from_the_config():
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > 0.0, hyperparameters={"boundary_bisections": 2}
    )
    model.theta = torch.nn.Parameter(ch.tensor([-1.0]))
    model.step_pre_hook(None, (), {})
    with ch.no_grad():
        model.theta.fill_(2.0)
    model.step_post_hook(None, (), {})
    # Two halvings keep half of 1/4 of the step from -1 toward 2.
    assert model.theta.item() == -0.625


def test_the_sublevel_set_takes_its_bisections_from_the_config():
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > 0.0,
        hyperparameters={"projection_bisections": 7, "iterations": 1},
        generator=ch.Generator().manual_seed(0),
    )
    model.fit(torch.distributions.Exponential(1.0).sample([200, 1]))
    assert model.projection_set is not None
    assert model.projection_set.bisection_steps == 7


def test_a_newton_step_keeps_the_domain():
    ch.manual_seed(0)
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > 0.0,
        hyperparameters={"optimizer": "newton"},
        generator=ch.Generator().manual_seed(0),
    )
    model.fit(torch.distributions.Exponential(1.0).sample([1000, 1]))
    optimizer = model.required_optimizer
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


def _newton_model(**hyperparameters) -> truncated_exponential.TruncatedExponential:
    """Return a one-step Newton fit on 200 draws, whose split trains on 160."""
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > 0.0,
        hyperparameters={"optimizer": "newton", "iterations": 1, **hyperparameters},
        generator=ch.Generator().manual_seed(0),
    )
    ch.manual_seed(0)
    model.fit(torch.distributions.Exponential(1.0).sample([200, 1]))
    return model


def _after_step(model, decrement_squared: float) -> None:
    """Run the step hooks as if Newton's step had measured decrement_squared."""
    status = convergence.Convergence(
        False, convergence.StopCriterion.DECREMENT, decrement_squared, 0.0, 1
    )
    optimizer = types.SimpleNamespace(convergence=status)
    model.step_pre_hook(optimizer, (), {})
    model.step_post_hook(optimizer, (), {})


def test_draws_double_only_once_the_decrement_reaches_their_noise_floor():
    model = _newton_model(num_samples=100, newton_max_draws=2.5)
    # One parameter at 100 draws: the noise floor is 2 / 100.
    model._draws = 100  # pylint: disable=protected-access
    _after_step(model, 0.05)
    assert model._draws == 100  # pylint: disable=protected-access
    _after_step(model, 0.01)
    assert model._draws == 200  # pylint: disable=protected-access
    assert model.criterion_params[4] == 200
    # The cap is 2.5 draws per training sample.
    _after_step(model, 0.001)
    _after_step(model, 0.0001)
    assert model._draws == 400  # pylint: disable=protected-access


def test_decrement_tolerance_rises_to_the_noise_floor_at_the_cap():
    model = _newton_model(newton_tolerance_scale=0.05, newton_max_draws=2.5)
    statistical = 0.05 * 1 / 160
    model._draws = 100  # pylint: disable=protected-access
    assert model.decrement_tolerance() == pytest.approx(statistical)
    model._draws = 400  # pylint: disable=protected-access
    assert model.decrement_tolerance() == pytest.approx(max(statistical, 2 / 400))


def test_a_newton_fit_records_how_it_converged():
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > 0.0,
        hyperparameters={"optimizer": "newton"},
        generator=ch.Generator().manual_seed(0),
    )
    ch.manual_seed(0)
    model.fit(torch.distributions.Exponential(1.0).sample([1000, 1]))
    reason = model.procedure.final.model_stop_reason
    assert isinstance(reason, convergence.Convergence) and reason.converged
    assert reason.value <= reason.tolerance
    assert str(reason) in model.summary()


def test_draw_cap_rounds_fractional_draws_up():
    model = _newton_model(newton_max_draws=1.001)
    assert model._max_draws == 161  # pylint: disable=protected-access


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
    # A single update may double the next gradient budget at the noise floor.
    assert model.criterion_params[4] in (5, 10)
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
    status = model.procedure.final.model_stop_reason
    assert isinstance(status, convergence.Convergence) and status.converged

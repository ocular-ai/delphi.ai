# Author: pstefanou12@
"""Tests for preconditioning the steps by the inverse curvature."""

import pytest
import torch as ch
from torch import distributions

from delphi.base import errors
from delphi.distributions.truncated import (
    known_truncated_multivariate_normal,
    truncated_inverse_gaussian,
)
from delphi.distributions.truncated.tests import helpers
from delphi.probability.exponential_family import inverse_gaussian


def _phi(z):
    return z[:, 0] > 1.5


def _sample():
    ch.manual_seed(0)
    target = inverse_gaussian.InverseGaussian(
        inverse_gaussian.InverseGaussian.to_natural(ch.tensor([1.0, 2.0])), 1
    )
    return helpers.generate_truncated_distribution_dataset(target, _phi, 1000)


def _one_step(sample, precondition: bool):
    model = truncated_inverse_gaussian.TruncatedInverseGaussian(
        _phi,
        sample.alpha,
        hyperparameters={
            "iterations": 1,
            "max_phases": 1,
            "optimizer": {"name": "sgd", "scheduler": None},
            "project": False,
            "precondition": precondition,
        },
    )
    # The same seed gives both fits the same batch and rejection draws.
    ch.manual_seed(1)
    model.fit(sample.S)
    assert model.final_params is not None and model.emp_theta is not None
    return model, (model.final_params - model.emp_theta).detach()


def test_steps_by_the_inverse_sample_covariance():
    sample = _sample()
    plain_model, plain = _one_step(sample, precondition=False)
    model, preconditioned = _one_step(sample, precondition=True)
    covariance = plain_model.train_loader_.dataset.S_grad.T.cov()
    expected = ch.linalg.solve(covariance, plain)  # pylint: disable=not-callable
    # Each step is read back as a difference of float32 thetas near -14.
    assert ch.allclose(preconditioned, expected, rtol=1e-2)

    # A persistent parameter must not accumulate hooks across forward passes.
    gradient = ch.ones_like(plain)
    for _ in range(2):
        model.zero_grad()
        model(None).backward(gradient)
        expected = ch.linalg.solve(covariance, gradient)  # pylint: disable=not-callable
        ch.testing.assert_close(model.theta.grad, expected, rtol=1e-3, atol=1e-5)


def test_off_by_default_outside_the_families_that_need_it():
    model = truncated_inverse_gaussian.TruncatedInverseGaussian(
        _phi, hyperparameters={"precondition": False}
    )
    assert not model.hp.precondition
    assert truncated_inverse_gaussian.TruncatedInverseGaussian(_phi).hp.precondition


def _gaussian_step(samples, precondition):
    """Take one unconstrained step using the same split and draws."""
    model = known_truncated_multivariate_normal.KnownTruncationMultivariateNormal(
        _phi,
        alpha=0.3,
        hyperparameters={
            "iterations": 1,
            "optimizer": {"name": "sgd", "lr": 1e-3, "scheduler": None},
            "project": False,
            "precondition": precondition,
        },
        generator=ch.Generator().manual_seed(1),
    )
    model.fit(samples)
    return model, (model.theta.detach() - model.emp_theta)


def test_gaussian_preconditions_mean_and_precision_together():
    """A joint solve mixes the two separately registered parameter blocks."""
    target = distributions.MultivariateNormal(
        ch.tensor([1.0, 0.0], dtype=ch.float64),
        ch.tensor([[1.0, 0.5], [0.5, 1.0]], dtype=ch.float64),
    )
    ch.manual_seed(0)
    sample = helpers.generate_truncated_distribution_dataset(target, _phi, 1000)
    plain, step = _gaussian_step(sample.S, False)
    model, actual = _gaussian_step(sample.S, True)
    covariance = plain.train_loader_.dataset.S_grad.T.cov()
    expected = ch.linalg.solve(covariance, step)  # pylint: disable=not-callable
    ch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-9)

    # Each new concatenation must receive exactly one joint transformation.
    for gradient in (ch.ones_like(step), ch.arange(5, dtype=step.dtype)):
        model.zero_grad()
        model(None).backward(gradient)
        expected = ch.linalg.solve(covariance, gradient)  # pylint: disable=not-callable
        ch.testing.assert_close(ch.cat([model.T.grad, model.v.grad]), expected)
    with ch.no_grad():
        ch.testing.assert_close(model(None), model.theta)


def test_dense_fisher_uses_enough_draws_without_changing_gradient_budget():
    """Four coordinates need a full covariance for 14 sufficient statistics."""
    samples = ch.randn(200, 4, generator=ch.Generator().manual_seed(0))
    model = known_truncated_multivariate_normal.KnownTruncationMultivariateNormal(
        lambda rows: rows[:, 0] > -100.0,
        alpha=0.99,
        hyperparameters={
            "iterations": 3,
            "batch_size": 4,
            "num_samples": 5,
            "optimizer": {
                "name": "sgd",
                "scheduler": {"name": "fisher", "refresh_every": 1},
            },
        },
        generator=ch.Generator().manual_seed(2),
    )
    model.fit(samples)
    assert model.procedure.iterations == 3
    assert model.criterion_params[-2] == 5
    assert model.schedule.mu > 0


def test_preconditioning_requires_enough_training_rows():
    """The empirical covariance cannot be full rank with too few rows."""
    samples = ch.randn(15, 4, generator=ch.Generator().manual_seed(0))
    model = known_truncated_multivariate_normal.KnownTruncationMultivariateNormal(
        lambda rows: rows[:, 0] > -100.0,
        alpha=0.99,
        hyperparameters={"iterations": 1, "precondition": True},
        generator=ch.Generator().manual_seed(2),
    )
    with pytest.raises(errors.EstimationError, match="12 training rows.*14 statistics"):
        model.fit(samples)

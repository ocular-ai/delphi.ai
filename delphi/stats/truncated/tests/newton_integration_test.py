# Author: pstefanou12@
"""Newton as the main optimizer of the truncated regressions."""

import math

import pytest
import torch as ch

from delphi.oracles import oracle
from delphi.stats.truncated import (
    sampling,
    truncated_lasso_regression,
    truncated_linear_regression,
    truncated_logistic_regression,
    truncated_multinomial_logistic_regression,
    truncated_probit_regression,
)
from delphi.stats.truncated.tests import classification, regression

_NEWTON = {"optimizer": "newton"}
_POSITIVE = oracle.Intervals((0.0, math.inf))


def _linear(**arguments):
    simulation = regression.simulate([1.0, -0.5], 0.5, _POSITIVE, 2000)
    model = truncated_linear_regression.TruncatedLinearRegression(
        simulation.phi, simulation.alpha, hyperparameters=_NEWTON, **arguments
    )
    return model, simulation


def _binary(estimator, noise):
    simulation = classification.simulate(
        [1.0, -0.5],
        0.5,
        classification.PiecewiseSurvival((-1.0, math.inf, 1.0)),
        4000,
        noise=noise,
    )
    model = estimator(simulation.phi, simulation.alpha, hyperparameters=_NEWTON)
    return model, simulation


def _multinomial():
    simulation = classification.simulate_multinomial(
        [[1.0, -0.5], [0.3, 0.8]],
        [0.2, -0.2],
        classification.ClassLatentSurvival(1, (-math.inf, 2.0, 1.0)),
        4000,
    )
    model = truncated_multinomial_logistic_regression.TruncatedMultinomialLogisticRegression(
        simulation.phi, simulation.alpha, hyperparameters=_NEWTON
    )
    return model, simulation


@pytest.mark.parametrize(
    "build, tolerance",
    [
        (lambda: _linear(noise_var=1.0), 0.15),
        (_linear, 0.15),
        (
            lambda: _binary(
                truncated_logistic_regression.TruncatedLogisticRegression,
                sampling.LOGISTIC_NOISE,
            ),
            0.25,
        ),
        (
            lambda: _binary(
                truncated_probit_regression.TruncatedProbitRegression,
                sampling.GAUSSIAN_NOISE,
            ),
            0.15,
        ),
        pytest.param(_multinomial, 0.35, marks=pytest.mark.long),
    ],
    ids=["known_variance", "unknown_variance", "logistic", "probit", "multinomial"],
)
def test_newton_converges_to_the_truth(build, tolerance):
    model, simulation = build()
    model.fit(simulation.X, simulation.y)
    assert model.converged_
    assert model.refinement is None
    assert simulation.error(model.coef_, model.intercept_) < tolerance


@pytest.mark.parametrize("noise_var", [1.0, None])
def test_exact_and_sampled_moments_give_one_fit(noise_var):
    """A plain callable hides the interval, so its moments are sampled."""
    simulation = regression.simulate([1.0, -0.5], 0.5, _POSITIVE, 2000)
    exact, sampled = (
        truncated_linear_regression.TruncatedLinearRegression(
            phi,
            simulation.alpha,
            noise_var=noise_var,
            generator=ch.Generator().manual_seed(0),
        ).fit(simulation.X, simulation.y)
        for phi in (_POSITIVE, lambda z: z > 0.0)
    )
    assert exact.converged_ and sampled.converged_
    error = exact.covariance().diagonal().sqrt()[: exact.coef_.numel()]
    assert ((exact.coef_ - sampled.coef_).flatten().abs() <= 0.25 * error).all()


@pytest.mark.parametrize(
    ("covariates", "outputs"), [(2, 2), (50, 3)], ids=["2x2", "50x3"]
)
def test_exact_moments_recover_every_output(covariates, outputs):
    """Each term lies within 0.1 of the truth, which least squares misses."""
    generator = ch.Generator().manual_seed(0)
    X = ch.randn(200000, covariates, generator=generator)  # pylint: disable=invalid-name
    truth = ch.randn(outputs, covariates, generator=generator)
    truth = 1.5 * truth / math.sqrt(covariates)
    noise_var = ch.linspace(1.0, 2.0, outputs)
    noise = ch.randn(200000, outputs, generator=generator) * noise_var.sqrt()
    y = X @ truth.T + 0.5 + noise
    kept = (y > 0.0).all(1)
    X, y = X[kept][:20000], y[kept][:20000]  # pylint: disable=invalid-name
    model = truncated_linear_regression.TruncatedLinearRegression(
        _POSITIVE, float(kept.float().mean()), generator=generator
    ).fit(X, y)
    assert model.converged_
    assert (model.emp_coef_ - truth).abs().max() > 0.1
    assert (model.coef_ - truth).abs().max() < 0.1
    assert (model.intercept_ - 0.5).abs().max() < 0.1
    assert (model.variance_ - noise_var).abs().max() < 0.1


def test_models_newton_cannot_fit_refuse_it():
    """The L1 penalty has no Hessian, and dependent data has its own step."""
    with pytest.raises(ValueError, match="Newton"):
        truncated_lasso_regression.TruncatedLassoRegression(
            _POSITIVE, noise_var=1.0, hyperparameters=_NEWTON
        )
    with pytest.raises(ValueError, match="Newton"):
        truncated_linear_regression.TruncatedLinearRegression(
            _POSITIVE, 0.5, noise_var=1.0, dependent=True, hyperparameters=_NEWTON
        )


@pytest.mark.long
def test_newton_draws_more_when_noise_stalls_it():
    """200 draws of so rare a set hold the decrement above its tolerance."""
    simulation = classification.simulate(
        [1.0, -0.5, 0.8],
        0.5,
        classification.PiecewiseSurvival((-0.5, 1.0, 1.0)),
        3000,
        noise=sampling.GAUSSIAN_NOISE,
        seed=0,
    )
    sampler = sampling.StratifiedLatentSampler(200)
    model = truncated_probit_regression.TruncatedProbitRegression(
        simulation.phi, simulation.alpha, sampler=sampler, hyperparameters=_NEWTON
    )
    model.fit(simulation.X, simulation.y)
    assert model.converged_
    assert model.sampler is sampler and sampler.num_samples == 200
    assert simulation.error(model.coef_, model.intercept_) < 0.4

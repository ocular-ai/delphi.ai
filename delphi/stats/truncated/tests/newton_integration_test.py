# Author: pstefanou12@
"""Newton as the main optimizer of the truncated regressions."""

import math

import pytest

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
_POSITIVE = regression.intervals((0.0, math.inf))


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

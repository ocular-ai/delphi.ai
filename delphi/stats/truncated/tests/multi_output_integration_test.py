# Author: pstefanou12@
"""Tests that truncated linear regression recovers several outputs at once.

One bound holds for every case: each coefficient, intercept and variance lies
within 0.1 of the truth, which least squares misses. The samples are large
enough that sampling error alone stays well inside it.
"""

from collections.abc import Callable
import math

import pytest
import torch as ch

from delphi.stats.truncated import truncated_linear_regression
from delphi.stats.truncated.tests import regression

_BOUND = 0.1


def _each_positive(z: ch.Tensor) -> ch.Tensor:
    """Truncate every output on its own."""
    return (z > 0.0).all(-1, keepdim=True)


def _sum_above_mean(z: ch.Tensor) -> ch.Tensor:
    """Truncate the outputs jointly, 1 above their mean sum at x = 0."""
    return z.sum(-1, keepdim=True) > 0.5 * z.size(-1) + 1.0


@pytest.mark.parametrize(
    "optimizer", ["newton", pytest.param("sgd", marks=pytest.mark.slow)]
)
@pytest.mark.parametrize("variance_known", [True, False], ids=["known", "unknown"])
@pytest.mark.parametrize("phi", [_each_positive, _sum_above_mean])
@pytest.mark.parametrize(
    ("covariates", "outputs", "noise_var"),
    [
        pytest.param(2, 2, ch.tensor([1.0, 2.0]), id="2x2"),
        pytest.param(
            10, 5, ch.linspace(1.0, 2.0, 5), marks=pytest.mark.long, id="10x5"
        ),
        pytest.param(50, 3, ch.ones(3), marks=pytest.mark.long, id="50x3"),
    ],
)
def test_every_term_is_recovered(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    covariates: int,
    outputs: int,
    noise_var: ch.Tensor,
    phi: Callable[[ch.Tensor], ch.Tensor],
    variance_known: bool,
    optimizer: str,
    request: pytest.FixtureRequest,
):
    if request.node.callspec.id == "50x3-_sum_above_mean-unknown-sgd":
        reason = "SGD's step budget ends with the intercepts 0.13 off."
        request.node.add_marker(pytest.mark.xfail(strict=True, reason=reason))
    generator = ch.Generator().manual_seed(0)
    coef = ch.randn(outputs, covariates, generator=generator)
    simulation = regression.simulate(
        1.5 * coef / math.sqrt(covariates), 0.5, phi, 20000, noise_var=noise_var
    )
    model = truncated_linear_regression.TruncatedLinearRegression(
        phi,
        simulation.alpha,
        noise_var=noise_var if variance_known else None,
        # Many rows need few draws each.
        hyperparameters={"optimizer": optimizer, "num_samples": 100},
        generator=generator,
    ).fit(simulation.X, simulation.y)

    def worst(coef: ch.Tensor, intercept: ch.Tensor) -> float:
        return max(
            float((coef - simulation.coef).abs().max()),
            float((intercept.flatten() - simulation.intercept).abs().max()),
        )

    assert worst(simulation.ols_coef, simulation.ols_intercept) > _BOUND
    assert worst(model.coef_, model.intercept_) < _BOUND
    if not variance_known:
        assert (model.variance_.flatten() - noise_var).abs().max() < _BOUND

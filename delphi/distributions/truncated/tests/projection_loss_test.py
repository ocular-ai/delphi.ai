# Author: pstefanou12@
"""Tests that the projection's NLL matches the full-sample NLL."""

from collections.abc import Callable
import functools

import pytest
import torch as ch
import torch.distributions

from delphi.distributions.truncated import (
    known_truncated_multivariate_normal,
    known_truncated_multivariate_normal_known_covariance,
    truncated_beta,
    truncated_beta_prime,
    truncated_binomial,
    truncated_boolean_product,
    truncated_chi2,
    truncated_continuous_bernoulli,
    truncated_dirichlet,
    truncated_exponential,
    truncated_exponential_family_distributions,
    truncated_gamma,
    truncated_gamma_unknown_concentration,
    truncated_geometric,
    truncated_gumbel,
    truncated_half_normal,
    truncated_inverse_gamma,
    truncated_inverse_gamma_unknown_concentration,
    truncated_inverse_gaussian,
    truncated_inverse_wishart,
    truncated_laplace,
    truncated_levy,
    truncated_log_normal,
    truncated_logarithmic,
    truncated_maxwell,
    truncated_multinomial,
    truncated_negative_binomial,
    truncated_normal,
    truncated_normal_known_variance,
    truncated_pareto,
    truncated_poisson,
    truncated_rayleigh,
    truncated_von_mises,
    truncated_weibull,
    truncated_wishart,
)
import delphi.oracle
from delphi.probability.exponential_family import (
    beta_prime,
    inverse_gaussian,
    inverse_wishart,
    levy,
    logarithmic,
    maxwell,
    rayleigh,
    wishart,
)
from delphi.projection_sets import domain
from delphi.utils import helpers

_Model = (
    truncated_exponential_family_distributions.TruncatedExponentialFamilyDistribution
)

# Each case builds a model from phi and keywords, and the sample's source.
_CASES: dict[
    str, tuple[Callable[..., _Model], Callable[[], torch.distributions.Distribution]]
] = {
    "beta": (
        truncated_beta.TruncatedBeta,
        lambda: torch.distributions.Beta(ch.tensor([2.0, 3.0]), ch.tensor([5.0, 2.0])),
    ),
    "beta_prime": (
        truncated_beta_prime.TruncatedBetaPrime,
        lambda: beta_prime.BetaPrime(
            beta_prime.BetaPrime.to_natural(ch.tensor([3.0, 2.0, 4.0, 6.0])), 2
        ),
    ),
    "binomial": (
        functools.partial(
            truncated_binomial.TruncatedBinomial, total_count=ch.tensor([10.0, 20.0])
        ),
        lambda: torch.distributions.Binomial(
            ch.tensor([10.0, 20.0]), ch.tensor([0.3, 0.5])
        ),
    ),
    "boolean_product": (
        truncated_boolean_product.TruncatedBooleanProduct,
        lambda: torch.distributions.Bernoulli(ch.tensor([0.3, 0.6])),
    ),
    "chi2": (
        truncated_chi2.TruncatedChi2,
        lambda: torch.distributions.Chi2(ch.tensor([4.0, 8.0])),
    ),
    "continuous_bernoulli": (
        truncated_continuous_bernoulli.TruncatedContinuousBernoulli,
        lambda: torch.distributions.ContinuousBernoulli(ch.tensor([0.2, 0.7])),
    ),
    "dirichlet": (
        truncated_dirichlet.TruncatedDirichlet,
        lambda: torch.distributions.Dirichlet(ch.tensor([2.0, 3.0, 4.0])),
    ),
    "exponential": (
        truncated_exponential.TruncatedExponential,
        lambda: torch.distributions.Exponential(ch.tensor([1.0, 2.0])),
    ),
    "gamma": (
        functools.partial(
            truncated_gamma.TruncatedGamma, concentration=ch.tensor([2.0, 3.0])
        ),
        lambda: torch.distributions.Gamma(ch.tensor([2.0, 3.0]), ch.tensor([1.0, 0.5])),
    ),
    "gamma_unknown_concentration": (
        truncated_gamma_unknown_concentration.TruncatedGammaUnknownConcentration,
        lambda: torch.distributions.Gamma(ch.tensor([2.0, 3.0]), ch.tensor([1.0, 0.5])),
    ),
    "geometric": (
        truncated_geometric.TruncatedGeometric,
        lambda: torch.distributions.Geometric(ch.tensor([0.3, 0.6])),
    ),
    "gumbel": (
        functools.partial(
            truncated_gumbel.TruncatedGumbel, scale=ch.tensor([1.0, 2.0])
        ),
        lambda: torch.distributions.Gumbel(
            ch.tensor([0.0, 1.0]), ch.tensor([1.0, 2.0])
        ),
    ),
    "half_normal": (
        truncated_half_normal.TruncatedHalfNormal,
        lambda: torch.distributions.HalfNormal(ch.tensor([1.5, 0.5])),
    ),
    "inverse_gamma": (
        functools.partial(
            truncated_inverse_gamma.TruncatedInverseGamma,
            concentration=ch.tensor([3.0, 4.0]),
        ),
        lambda: torch.distributions.InverseGamma(
            ch.tensor([3.0, 4.0]), ch.tensor([2.0, 1.0])
        ),
    ),
    "inverse_gamma_unknown_concentration": (
        truncated_inverse_gamma_unknown_concentration.TruncatedInverseGammaUnknownConcentration,
        lambda: torch.distributions.InverseGamma(
            ch.tensor([3.0, 4.0]), ch.tensor([2.0, 1.0])
        ),
    ),
    "inverse_gaussian": (
        truncated_inverse_gaussian.TruncatedInverseGaussian,
        lambda: inverse_gaussian.InverseGaussian(
            inverse_gaussian.InverseGaussian.to_natural(
                ch.tensor([1.0, 2.0, 2.0, 4.0])
            ),
            2,
        ),
    ),
    "inverse_wishart": (
        truncated_inverse_wishart.TruncatedInverseWishart,
        lambda: inverse_wishart.InverseWishart(
            inverse_wishart.InverseWishart.to_natural(
                ch.cat(
                    [
                        ch.tensor([8.0]),
                        helpers.vech(ch.tensor([[10.0, 2.5], [2.5, 5.0]])),
                    ]
                )
            ),
            3,
        ),
    ),
    "laplace": (
        functools.partial(
            truncated_laplace.TruncatedLaplace, loc=ch.tensor([0.0, 1.0])
        ),
        lambda: torch.distributions.Laplace(
            ch.tensor([0.0, 1.0]), ch.tensor([1.0, 0.5])
        ),
    ),
    "levy": (
        functools.partial(truncated_levy.TruncatedLevy, loc=ch.tensor([1.0, -1.0])),
        lambda: levy.Levy(
            ch.tensor([1.0, -1.0]), levy.Levy.to_natural(ch.tensor([2.0, 0.5])), 2
        ),
    ),
    "log_normal": (
        truncated_log_normal.TruncatedLogNormal,
        lambda: torch.distributions.LogNormal(
            ch.tensor([0.0, 1.0]), ch.tensor([0.5, 1.0])
        ),
    ),
    "logarithmic": (
        truncated_logarithmic.TruncatedLogarithmic,
        lambda: logarithmic.Logarithmic(
            logarithmic.Logarithmic.to_natural(ch.tensor([0.9, 0.7])), 2
        ),
    ),
    "maxwell": (
        truncated_maxwell.TruncatedMaxwell,
        lambda: maxwell.Maxwell(maxwell.Maxwell.to_natural(ch.tensor([1.5, 0.5])), 2),
    ),
    "multinomial": (
        functools.partial(truncated_multinomial.TruncatedMultinomial, total_count=10),
        lambda: torch.distributions.Multinomial(10, ch.tensor([0.2, 0.3, 0.5])),
    ),
    "multivariate_normal": (
        known_truncated_multivariate_normal.KnownTruncationMultivariateNormal,
        lambda: torch.distributions.MultivariateNormal(
            ch.tensor([1.0, -1.0]), ch.tensor([[2.0, 1.0], [1.0, 2.0]])
        ),
    ),
    "multivariate_normal_known_covariance": (
        functools.partial(
            known_truncated_multivariate_normal_known_covariance.KnownTruncationMultivariateNormalKnownCovariance,
            covariance_matrix=ch.tensor([[2.0, 1.0], [1.0, 2.0]]),
        ),
        lambda: torch.distributions.MultivariateNormal(
            ch.tensor([1.0, -1.0]), ch.tensor([[2.0, 1.0], [1.0, 2.0]])
        ),
    ),
    "negative_binomial": (
        functools.partial(
            truncated_negative_binomial.TruncatedNegativeBinomial,
            total_count=ch.tensor([4.0, 6.0]),
        ),
        lambda: torch.distributions.NegativeBinomial(
            ch.tensor([4.0, 6.0]), ch.tensor([0.5, 0.3])
        ),
    ),
    "normal": (
        truncated_normal.TruncatedNormal,
        lambda: torch.distributions.MultivariateNormal(ch.ones(1), 2.0 * ch.eye(1)),
    ),
    "normal_known_variance": (
        functools.partial(
            truncated_normal_known_variance.TruncatedNormalKnownVariance,
            covariance_matrix=2.0 * ch.eye(1),
        ),
        lambda: torch.distributions.MultivariateNormal(ch.ones(1), 2.0 * ch.eye(1)),
    ),
    "pareto": (
        functools.partial(
            truncated_pareto.TruncatedPareto, scale=ch.tensor([1.0, 2.0])
        ),
        lambda: torch.distributions.Pareto(
            ch.tensor([1.0, 2.0]), ch.tensor([3.0, 4.0])
        ),
    ),
    "poisson": (
        truncated_poisson.TruncatedPoisson,
        lambda: torch.distributions.Poisson(ch.tensor([3.0, 6.0])),
    ),
    "rayleigh": (
        truncated_rayleigh.TruncatedRayleigh,
        lambda: rayleigh.Rayleigh(
            rayleigh.Rayleigh.to_natural(ch.tensor([1.5, 0.5])), 2
        ),
    ),
    "von_mises": (
        truncated_von_mises.TruncatedVonMises,
        lambda: torch.distributions.VonMises(
            ch.tensor([0.0, 1.0]), ch.tensor([2.0, 4.0])
        ),
    ),
    "weibull": (
        functools.partial(
            truncated_weibull.TruncatedWeibull, concentration=ch.tensor([2.0, 3.0])
        ),
        lambda: torch.distributions.Weibull(
            ch.tensor([1.0, 2.0]), ch.tensor([2.0, 3.0])
        ),
    ),
    "wishart": (
        truncated_wishart.TruncatedWishart,
        lambda: wishart.Wishart(
            wishart.Wishart.to_natural(
                ch.cat(
                    [
                        ch.tensor([6.0]),
                        helpers.vech(ch.tensor([[2.0, 0.5], [0.5, 1.0]])),
                    ]
                )
            ),
            3,
        ),
    ),
}


@pytest.mark.parametrize("family", sorted(_CASES))
def test_matches_the_full_sample_nll(family):
    build, target = _CASES[family]
    generator = ch.Generator().manual_seed(0)
    ch.manual_seed(0)
    sample = target().sample([1000]).reshape(1000, -1)
    model = build(
        delphi.oracle.Identity(),
        hyperparameters={
            "iterations": 1,
            "max_phases": 1,
            "warm_start_iterations": None,
        },
        generator=generator,
    )
    model.fit(sample)
    loss = model._projection_loss()  # pylint: disable=protected-access
    start = model.emp_theta.detach()
    thetas = [start, model.final_params.detach()]
    for scale in (0.02, 0.1):
        step = start * (1.0 + scale * ch.randn(start.shape, generator=generator))
        domain_set = domain.DomainSet(start, model._constraints)  # pylint: disable=protected-access
        thetas.append(domain_set.project(step))
    for theta in thetas:
        expected = model._compute_nll(theta)  # pylint: disable=protected-access
        assert loss(theta) == pytest.approx(expected, rel=1e-6, abs=1e-6)

# Author: pstefanou12@
"""One fixed, moderate fit per delphi estimator, for ``tools.benchmark``.

``CASES`` maps an estimator's class name to a ``Case``, whose ``build``
draws a synthetic sample and returns the unfit model with its ``fit``
arguments; only the fit is timed. Every estimator ``tools.benchmark``
discovers needs a case here, and a run fails on one without. Each case
mirrors a known-truncation test of its family at a size that fits in a few
seconds, drawing its own data so the tools never import test modules,
which the wheel leaves out.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
from typing import Any, Optional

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
    unknown_truncated_multivariate_normal,
    unknown_truncated_multivariate_normal_known_covariance,
    unknown_truncated_normal,
    unknown_truncated_normal_known_variance,
)
from delphi.learning import constrained_regression, l1_regression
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
from delphi.stats.linear import lasso
from delphi.stats.truncated import (
    sampling,
    truncated_lasso_regression,
    truncated_linear_regression,
    truncated_logistic_regression,
    truncated_multinomial_logistic_regression,
    truncated_probit_regression,
)
from delphi.torchnomials import hermite
from delphi.utils import helpers

# Truncated samples per distribution fit, as in the family tests.
SAMPLES = 10000

# Discovered classes that are bases rather than estimators: their
# subclasses supply what a fit needs, here the latent noise law.
BASES = frozenset({"TruncatedBinaryRegression"})

Oracle = Callable[[ch.Tensor], ch.Tensor]


@dataclasses.dataclass(frozen=True)
class Case:
    """A benchmark fit.

    Attributes:
        build: Draws the data and returns the unfit model and the
            arguments its ``fit`` takes.
    """

    build: Callable[[], tuple[Any, Sequence[Any]]]


def truncated_sample(
    target: torch.distributions.Distribution, phi: Oracle, size: int = SAMPLES
) -> tuple[ch.Tensor, float]:
    """Draw from target until size samples satisfy phi.

    Args:
        target: The untruncated distribution.
        phi: Truncation oracle over a batch of samples.
        size: Accepted samples to return.

    Returns:
        The accepted samples and the fraction of draws accepted.
    """
    accepted, kept, drawn = [], 0, 0
    while kept < size:
        draws = target.sample([size])
        inside = phi(draws).reshape(size).bool()
        accepted.append(draws[inside])
        kept += int(inside.sum())
        drawn += size
    return ch.cat(accepted)[:size], kept / drawn


def _family(
    model: Callable[..., Any],
    target: Callable[[], torch.distributions.Distribution],
    phi: Oracle,
    *model_args: Any,
    hyperparameters: Optional[Mapping[str, Any]] = None,
) -> Case:
    """Return the case of a family fit as ``model(phi, *args, alpha)``."""

    def build() -> tuple[Any, Sequence[Any]]:
        sample, alpha = truncated_sample(target(), phi)
        return model(phi, *model_args, alpha, hyperparameters=hyperparameters), (
            sample,
        )

    return Case(build)


def _first_above(threshold: float) -> Oracle:
    return lambda z: z[:, 0] > threshold


def _first_below(threshold: float) -> Oracle:
    return lambda z: z[:, 0] < threshold


def _not_both_set(z: ch.Tensor) -> ch.Tensor:
    return ~((z[:, 0] == 1) & (z[:, 1] == 1))


def _correlated(dims: int) -> torch.distributions.MultivariateNormal:
    index = ch.arange(dims, dtype=ch.float32)
    correlation = 0.5 ** (index[:, None] - index[None, :]).abs()
    return torch.distributions.MultivariateNormal(
        ch.linspace(-1.0, 1.0, dims), 2.0 * correlation
    )


def _vech_canonical(df: float, scale: ch.Tensor) -> ch.Tensor:
    return ch.cat([ch.tensor([df]), helpers.vech(scale)])


def _wishart() -> wishart.Wishart:
    canonical = _vech_canonical(5.0, ch.tensor([[2.0, 0.5], [0.5, 1.0]]))
    return wishart.Wishart(wishart.Wishart.to_natural(canonical), 3)


def _inverse_wishart() -> inverse_wishart.InverseWishart:
    canonical = _vech_canonical(8.0, ch.tensor([[10.0, 2.5], [2.5, 5.0]]))
    return inverse_wishart.InverseWishart(
        inverse_wishart.InverseWishart.to_natural(canonical), 3
    )


def _normal_case(model: Callable[..., Any], *model_args: Any) -> Case:
    """Return a two-dimensional normal fit given phi, half its mass cut."""
    phi = _first_above(-1.0)

    def build() -> tuple[Any, Sequence[Any]]:
        sample, alpha = truncated_sample(_correlated(2), phi)
        return model(phi, *model_args, alpha), (sample,)

    return Case(build)


def _univariate_normal(model: Callable[..., Any], *model_args: Any) -> Case:
    """Return a one-dimensional normal fit given phi, left of 0 cut."""
    phi = _first_above(0.0)

    def build() -> tuple[Any, Sequence[Any]]:
        target = torch.distributions.MultivariateNormal(ch.zeros(1), ch.eye(1))
        sample, alpha = truncated_sample(target, phi)
        return model(phi, *model_args, alpha), (sample,)

    return Case(build)


def _unknown_case(model: Callable[[], Any], dims: int) -> Case:
    """Return a normal fit without phi, cut by two half spaces in 2d."""

    def phi(z: ch.Tensor) -> ch.Tensor:
        return (z[:, :dims] > -0.5).all(dim=1)

    def build() -> tuple[Any, Sequence[Any]]:
        target = torch.distributions.MultivariateNormal(ch.zeros(dims), ch.eye(dims))
        sample, _ = truncated_sample(target, phi, 20000)
        return model(), (sample,)

    return Case(build)


def _regression_sample(
    dims: int, size: int, phi: Oracle, noise: Callable[[int], ch.Tensor]
) -> tuple[ch.Tensor, ch.Tensor, float]:
    """Draw x ~ N(0, I) and z = w^T x + 0.5 + noise until size pass phi."""
    weight = ch.ones(dims, 1) / math.sqrt(dims)
    kept_x, kept_z, kept, drawn = [], [], 0, 0
    while kept < size:
        x = ch.randn(size, dims)
        z = x @ weight + 0.5 + noise(size)
        inside = phi(z[:, None, :]).reshape(size).bool()
        kept_x.append(x[inside])
        kept_z.append(z[inside])
        kept += int(inside.sum())
        drawn += size
    return ch.cat(kept_x)[:size], ch.cat(kept_z)[:size], kept / drawn


def _positive(z: ch.Tensor) -> ch.Tensor:
    return z > 0.0


def _latent_above_minus_one(z: ch.Tensor) -> ch.Tensor:
    return z > -1.0


def _linear_regression() -> tuple[Any, Sequence[Any]]:
    x, y, alpha = _regression_sample(10, 5000, _positive, lambda n: ch.randn(n, 1))
    model = truncated_linear_regression.TruncatedLinearRegression(_positive, alpha)
    return model, (x, y)


def _lasso_regression() -> tuple[Any, Sequence[Any]]:
    x, y, alpha = _regression_sample(50, 1000, _positive, lambda n: ch.randn(n, 1))
    model = truncated_lasso_regression.TruncatedLassoRegression(
        _positive, alpha, noise_var=1.0
    )
    return model, (x, y)


def _binary(model: Callable[..., Any], noise: sampling.LatentNoise) -> Case:
    """Return a five-dimensional classifier fit, latents below -1 cut."""

    def draw_noise(size: int) -> ch.Tensor:
        uniform = ch.rand(size, 1, dtype=ch.float64).clamp(1e-15, 1.0 - 1e-15)
        return noise.icdf(uniform).float()

    def build() -> tuple[Any, Sequence[Any]]:
        x, z, _ = _regression_sample(5, 5000, _latent_above_minus_one, draw_noise)
        return model(_latent_above_minus_one), (x, (z >= 0).float())

    return Case(build)


def _wide_margin(z: ch.Tensor) -> ch.Tensor:
    top = z.topk(2, dim=-1).values
    return top[..., 0] - top[..., 1] > 0.8


def _multinomial_logistic() -> tuple[Any, Sequence[Any]]:
    weight = ch.tensor([[1.0, -0.5, 0.5], [-0.5, 1.0, 0.5]])
    kept_x, kept_y, kept = [], [], 0
    while kept < 5000:
        x = ch.randn(5000, 3)
        logits = ch.nn.functional.pad(x @ weight.T, (1, 0))
        z = logits + torch.distributions.Gumbel(0.0, 1.0).sample(logits.shape)
        inside = _wide_margin(z[:, None, :]).reshape(-1)
        kept_x.append(x[inside])
        kept_y.append(z[inside].argmax(1, keepdim=True))
        kept += int(inside.sum())
    model = truncated_multinomial_logistic_regression.TruncatedMultinomialLogisticRegression(
        _wide_margin
    )
    return model, (ch.cat(kept_x)[:5000], ch.cat(kept_y)[:5000])


def _l1_regression() -> tuple[Any, Sequence[Any]]:
    x = ch.randn(5000, 20, dtype=ch.float64)
    y = x @ ch.randn(20, dtype=ch.float64) + 0.01 * ch.randn(5000, dtype=ch.float64)
    outliers = ch.randperm(5000)[:1000]
    y[outliers] += 50.0 * ch.randn(1000, dtype=ch.float64)
    return l1_regression.L1Regression(), (x, y)


def _constrained_regression() -> tuple[Any, Sequence[Any]]:
    basis = hermite.Hermite(4, 2, prob=True, norm=True)
    normal = torch.distributions.MultivariateNormal(
        ch.zeros(2, dtype=ch.float64), ch.eye(2, dtype=ch.float64)
    )
    population = normal.sample((20000,))
    centre = ch.tensor([0.5, 0.0], dtype=ch.float64)
    inside = (population - centre).norm(dim=1) <= 1.0
    positive = basis.basis(population[inside][:2000])
    reference = basis.basis(normal.sample((2000,)))
    model = constrained_regression.ConstrainedRegression(hyperparameters={"rho": 1e-2})
    return model, (positive, reference)


def _lasso() -> tuple[Any, Sequence[Any]]:
    x = ch.randn(500, 200, dtype=ch.float64)
    coef = ch.zeros(200, dtype=ch.float64)
    coef[:10] = 1.0
    y = x @ coef + ch.randn(500, dtype=ch.float64)
    return lasso.Lasso(0.1), (x, y)


CASES: Mapping[str, Case] = {
    "TruncatedBeta": _family(
        truncated_beta.TruncatedBeta,
        lambda: torch.distributions.Beta(ch.tensor([2.0]), ch.tensor([3.0])),
        _first_above(0.5),
    ),
    "TruncatedBetaPrime": _family(
        truncated_beta_prime.TruncatedBetaPrime,
        lambda: beta_prime.BetaPrime(
            beta_prime.BetaPrime.to_natural(ch.tensor([3.0, 4.0])), 1
        ),
        _first_above(1.5),
    ),
    "TruncatedBinomial": _family(
        truncated_binomial.TruncatedBinomial,
        lambda: torch.distributions.Binomial(ch.tensor([10.0]), ch.tensor([0.3])),
        _first_above(4.0),
        ch.tensor([10.0]),
    ),
    "TruncatedBooleanProduct": _family(
        truncated_boolean_product.TruncatedBooleanProduct,
        lambda: torch.distributions.Bernoulli(ch.tensor([0.5, 0.75])),
        _not_both_set,
        hyperparameters={"batch_size": 1, "lr": 1e-1, "project": False},
    ),
    "TruncatedChi2": _family(
        truncated_chi2.TruncatedChi2,
        lambda: torch.distributions.Chi2(ch.tensor([4.0])),
        _first_above(5.0),
    ),
    "TruncatedContinuousBernoulli": _family(
        truncated_continuous_bernoulli.TruncatedContinuousBernoulli,
        lambda: torch.distributions.ContinuousBernoulli(ch.tensor([0.8])),
        _first_below(0.5),
    ),
    "TruncatedDirichlet": _family(
        truncated_dirichlet.TruncatedDirichlet,
        lambda: torch.distributions.Dirichlet(ch.tensor([2.0, 3.0, 4.0])),
        _first_above(0.3),
    ),
    "TruncatedExponential": _family(
        truncated_exponential.TruncatedExponential,
        lambda: torch.distributions.Exponential(ch.tensor([1.0])),
        _first_above(1.0),
        hyperparameters={"batch_size": 1},
    ),
    "TruncatedGamma": _family(
        truncated_gamma.TruncatedGamma,
        lambda: torch.distributions.Gamma(ch.tensor([2.0]), ch.tensor([1.0])),
        _first_above(2.0),
        ch.tensor([2.0]),
    ),
    "TruncatedGammaUnknownConcentration": _family(
        truncated_gamma_unknown_concentration.TruncatedGammaUnknownConcentration,
        lambda: torch.distributions.Gamma(ch.tensor([3.0]), ch.tensor([2.0])),
        _first_above(2.0),
    ),
    "TruncatedGeometric": _family(
        truncated_geometric.TruncatedGeometric,
        lambda: torch.distributions.Geometric(ch.tensor([0.3])),
        _first_above(2.0),
    ),
    "TruncatedGumbel": _family(
        truncated_gumbel.TruncatedGumbel,
        lambda: torch.distributions.Gumbel(ch.tensor([1.0]), ch.tensor([2.0])),
        _first_above(4.0),
        ch.tensor([2.0]),
    ),
    "TruncatedHalfNormal": _family(
        truncated_half_normal.TruncatedHalfNormal,
        lambda: torch.distributions.HalfNormal(ch.tensor([1.5])),
        _first_above(2.0),
    ),
    "TruncatedInverseGamma": _family(
        truncated_inverse_gamma.TruncatedInverseGamma,
        lambda: torch.distributions.InverseGamma(ch.tensor([3.0]), ch.tensor([2.0])),
        _first_above(1.2),
        ch.tensor([3.0]),
    ),
    "TruncatedInverseGammaUnknownConcentration": _family(
        truncated_inverse_gamma_unknown_concentration.TruncatedInverseGammaUnknownConcentration,
        lambda: torch.distributions.InverseGamma(ch.tensor([3.0]), ch.tensor([2.0])),
        _first_above(1.2),
    ),
    "TruncatedInverseGaussian": _family(
        truncated_inverse_gaussian.TruncatedInverseGaussian,
        lambda: inverse_gaussian.InverseGaussian(
            inverse_gaussian.InverseGaussian.to_natural(ch.tensor([1.0, 2.0])), 1
        ),
        _first_above(1.5),
    ),
    "TruncatedInverseWishart": _family(
        truncated_inverse_wishart.TruncatedInverseWishart,
        _inverse_wishart,
        _first_above(2.0),
    ),
    "TruncatedLaplace": _family(
        truncated_laplace.TruncatedLaplace,
        lambda: torch.distributions.Laplace(ch.tensor([0.0]), ch.tensor([1.0])),
        _first_above(1.0),
        ch.tensor([0.0]),
    ),
    "TruncatedLevy": _family(
        truncated_levy.TruncatedLevy,
        lambda: levy.Levy(ch.tensor([1.0]), levy.Levy.to_natural(ch.tensor([2.0])), 1),
        _first_below(4.0),
        ch.tensor([1.0]),
    ),
    "TruncatedLogNormal": _family(
        truncated_log_normal.TruncatedLogNormal,
        lambda: torch.distributions.LogNormal(ch.tensor([0.0]), ch.tensor([1.0])),
        _first_above(1.0),
    ),
    "TruncatedLogarithmic": _family(
        truncated_logarithmic.TruncatedLogarithmic,
        lambda: logarithmic.Logarithmic(
            logarithmic.Logarithmic.to_natural(ch.tensor([0.9])), 1
        ),
        _first_above(5.0),
    ),
    "TruncatedMaxwell": _family(
        truncated_maxwell.TruncatedMaxwell,
        lambda: maxwell.Maxwell(maxwell.Maxwell.to_natural(ch.tensor([1.5])), 1),
        _first_above(3.0),
    ),
    "TruncatedMultinomial": _family(
        truncated_multinomial.TruncatedMultinomial,
        lambda: torch.distributions.Multinomial(10, ch.tensor([0.2, 0.3, 0.5])),
        lambda z: z[:, 0] >= 4,
        10,
    ),
    "TruncatedNegativeBinomial": _family(
        truncated_negative_binomial.TruncatedNegativeBinomial,
        lambda: torch.distributions.NegativeBinomial(
            ch.tensor([4.0]), ch.tensor([0.5])
        ),
        _first_above(5.0),
        ch.tensor([4.0]),
    ),
    "TruncatedPareto": _family(
        truncated_pareto.TruncatedPareto,
        lambda: torch.distributions.Pareto(ch.tensor([1.0]), ch.tensor([2.5])),
        _first_above(2.0),
        ch.tensor([1.0]),
    ),
    "TruncatedPoisson": _family(
        truncated_poisson.TruncatedPoisson,
        lambda: torch.distributions.Poisson(ch.tensor([1.0])),
        _first_above(1.0),
        hyperparameters={"batch_size": 1},
    ),
    "TruncatedRayleigh": _family(
        truncated_rayleigh.TruncatedRayleigh,
        lambda: rayleigh.Rayleigh(rayleigh.Rayleigh.to_natural(ch.tensor([1.5])), 1),
        _first_above(3.0),
    ),
    "TruncatedVonMises": _family(
        truncated_von_mises.TruncatedVonMises,
        lambda: torch.distributions.VonMises(ch.tensor([0.0]), ch.tensor([2.0])),
        _first_above(0.3),
    ),
    "TruncatedWeibull": _family(
        truncated_weibull.TruncatedWeibull,
        lambda: torch.distributions.Weibull(ch.tensor([1.0]), ch.tensor([2.0])),
        _first_above(1.0),
        ch.tensor([2.0]),
    ),
    "TruncatedWishart": _family(
        truncated_wishart.TruncatedWishart,
        _wishart,
        _first_above(12.0),
    ),
    "TruncatedNormal": _univariate_normal(truncated_normal.TruncatedNormal),
    "TruncatedNormalKnownVariance": _univariate_normal(
        truncated_normal_known_variance.TruncatedNormalKnownVariance, ch.eye(1)
    ),
    "KnownTruncationMultivariateNormal": _normal_case(
        known_truncated_multivariate_normal.KnownTruncationMultivariateNormal
    ),
    "KnownTruncationMultivariateNormalKnownCovariance": _normal_case(
        known_truncated_multivariate_normal_known_covariance.KnownTruncationMultivariateNormalKnownCovariance,
        _correlated(2).covariance_matrix,
    ),
    "UnknownTruncationNormal": _unknown_case(
        unknown_truncated_normal.UnknownTruncationNormal, 1
    ),
    "UnknownTruncationNormalKnownVariance": _unknown_case(
        lambda: (
            unknown_truncated_normal_known_variance.UnknownTruncationNormalKnownVariance(
                ch.eye(1)
            )
        ),
        1,
    ),
    "UnknownTruncationMultivariateNormal": _unknown_case(
        unknown_truncated_multivariate_normal.UnknownTruncationMultivariateNormal, 2
    ),
    "UnknownTruncationMultivariateNormalKnownCovariance": _unknown_case(
        lambda: (
            unknown_truncated_multivariate_normal_known_covariance.UnknownTruncationMultivariateNormalKnownCovariance(
                ch.eye(2)
            )
        ),
        2,
    ),
    "TruncatedLinearRegression": Case(_linear_regression),
    "TruncatedLassoRegression": Case(_lasso_regression),
    "TruncatedLogisticRegression": _binary(
        truncated_logistic_regression.TruncatedLogisticRegression,
        sampling.LOGISTIC_NOISE,
    ),
    "TruncatedProbitRegression": _binary(
        truncated_probit_regression.TruncatedProbitRegression,
        sampling.GAUSSIAN_NOISE,
    ),
    "TruncatedMultinomialLogisticRegression": Case(_multinomial_logistic),
    "L1Regression": Case(_l1_regression),
    "ConstrainedRegression": Case(_constrained_regression),
    "Lasso": Case(_lasso),
}

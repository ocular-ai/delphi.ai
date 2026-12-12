# Author: pstefanou12@
"""The normal family: 1-d and multivariate, with a known truncation set.

Every set here is a half-space ``{x : normal^T x >= offset}``, whose mass
under a normal has a closed form, so the exact truncated NLL and its MLE are
available as a reference. ``"half_space"`` draws the normal at random from
the scenario's ``set_seed``; ``"box"`` bounds the first coordinate below,
which makes it also a box, the shape R's ``tmvtnorm`` fits. In one dimension
both are the interval ``(offset, inf)``. The offset is set so the set's
mass is the scenario's alpha.

Usage::

    from experiments.configs import base
    from experiments.families import normal

    family = normal.Normal()
    scenario = family.scenario(base.ScenarioConfig(dims=2, truncation="box"))
    sample = family.draw(scenario, 1000, ch.Generator().manual_seed(0))
    family.exact_mle(scenario, sample.samples)
"""

# pylint reads torch.linalg and torch.special functions as modules.
# pylint: disable=not-callable

from collections.abc import Mapping
import dataclasses
import math
from typing import Any, Optional, cast

import torch as ch
import torch.autograd.functional
import torch.distributions

from delphi.base import errors
from delphi.datasets import synthetic
from delphi.distributions.truncated import known_truncated_multivariate_normal
import delphi.oracle
from experiments.configs import base as base_configs
from experiments.families import base

TRUNCATIONS = ("half_space", "box")
_NEWTON_STEPS = 100
# Squared Newton decrement at which the float64 MLE has converged.
_DECREMENT_TOL = 1e-18
_ARMIJO = 1e-4


@dataclasses.dataclass(frozen=True)
class GaussianScenario(base.Scenario):
    """A normal truncated to ``{x : normal^T x >= offset}``.

    Attributes:
        normal: Unit normal of the half-space, shaped (dims,).
        offset: The threshold on ``normal^T x``.
    """

    normal: ch.Tensor
    offset: float

    def box(self) -> Optional[tuple[ch.Tensor, ch.Tensor]]:
        """Return the set as (lower, upper) ends, or None if not a box."""
        if int((self.normal != 0).sum()) != 1:
            return None
        index = int(self.normal.abs().argmax())
        lower = ch.full_like(self.normal, -math.inf)
        upper = ch.full_like(self.normal, math.inf)
        bound = self.offset / float(self.normal[index])
        if self.normal[index] > 0:
            lower[index] = bound
        else:
            upper[index] = bound
        return lower, upper


class Normal:
    """The normal family; see the module docstring."""

    def scenario(self, config: base_configs.ScenarioConfig) -> GaussianScenario:
        """Return a correlated normal truncated to the config's set.

        Raises:
            errors.InvalidArgumentValueError: If the truncation is unknown.
        """
        if config.truncation not in TRUNCATIONS:
            raise errors.InvalidArgumentValueError(
                f"truncation must be one of {TRUNCATIONS}; got {config.truncation!r}."
            )
        truth = synthetic.correlated_normal(config.dims)
        if config.truncation == "box":
            normal = ch.zeros(config.dims)
            normal[0] = 1.0
        else:
            generator = ch.Generator().manual_seed(config.set_seed)
            normal = ch.randn(config.dims, generator=generator)
            normal = normal / normal.norm()
        scale = (normal @ truth.covariance_matrix @ normal).sqrt()
        quantile = ch.special.ndtri(ch.tensor(1.0 - config.alpha))
        offset = float(normal @ truth.loc + scale * quantile)
        if config.truncation == "box":
            low = ch.full((config.dims,), -math.inf)
            low[0] = offset
            phi: synthetic.Oracle = delphi.oracle.Box(
                low, ch.full((config.dims,), math.inf)
            )
        else:
            phi = delphi.oracle.HalfSpace(normal, offset)
        return GaussianScenario(config, truth, phi, config.alpha, normal, offset)

    def draw(
        self, scenario: base.Scenario, num_samples: int, generator: ch.Generator
    ) -> synthetic.TruncatedSample:
        """Return a truncated sample of the scenario's target."""
        return synthetic.sample_truncated(
            scenario.truth, scenario.phi, num_samples, generator
        )

    def estimator(
        self,
        scenario: base.Scenario,
        hyperparameters: Mapping[str, Any],
        generator: ch.Generator,
    ) -> known_truncated_multivariate_normal.KnownTruncationMultivariateNormal:
        """Return delphi's known-truncation normal for the scenario."""
        return known_truncated_multivariate_normal.KnownTruncationMultivariateNormal(
            scenario.phi,
            scenario.alpha,
            hyperparameters=dict(hyperparameters),
            generator=generator,
        )

    def parameters(
        self, distribution: torch.distributions.Distribution
    ) -> base.Parameters:
        """Return the mean and covariance, in float64."""
        normal = cast(torch.distributions.MultivariateNormal, distribution)
        return {
            "loc": normal.mean.double(),
            "covariance_matrix": normal.covariance_matrix.double(),
        }

    def distribution(
        self, parameters: base.Parameters
    ) -> torch.distributions.MultivariateNormal:
        """Return the normal with the given mean and covariance."""
        return torch.distributions.MultivariateNormal(
            parameters["loc"].double(), parameters["covariance_matrix"].double()
        )

    def unstandardize(
        self, parameters: base.Parameters, loc: ch.Tensor, scale: ch.Tensor
    ) -> base.Parameters:
        """Map a standardized fit's mean and covariance back to x's units."""
        loc, scale = loc.double(), scale.double()
        return {
            "loc": parameters["loc"] * scale + loc,
            "covariance_matrix": parameters["covariance_matrix"]
            * (scale[:, None] * scale[None, :]),
        }

    def naive(self, samples: ch.Tensor) -> base.Parameters:
        """Return the sample mean and the biased sample covariance."""
        samples = samples.double()
        loc = samples.mean(0)
        centered = samples - loc
        return {
            "loc": loc,
            "covariance_matrix": centered.T @ centered / samples.size(0),
        }

    def exact_mle(
        self, scenario: base.Scenario, samples: ch.Tensor
    ) -> Optional[base.Parameters]:
        """Return the truncated MLE by float64 Newton on the exact NLL.

        The NLL is convex in the natural parameters, the precision and the
        precision times the mean, so Newton from the naive estimate with a
        backtracking line search finds the global minimum.
        """
        if not isinstance(scenario, GaussianScenario):
            return None
        dims = samples.size(1)
        nll = _ExactNLL(scenario, samples)
        start = self.naive(samples)
        precision = ch.linalg.inv(start["covariance_matrix"])
        theta = ch.cat([_vech(precision), precision @ start["loc"]])
        theta = _minimize(nll, theta)
        precision = _unvech(theta[:-dims], dims)
        covariance = ch.linalg.inv(precision)
        return {"loc": covariance @ theta[-dims:], "covariance_matrix": covariance}


def _vech(matrix: ch.Tensor) -> ch.Tensor:
    rows, cols = ch.tril_indices(matrix.size(0), matrix.size(0))
    return matrix[rows, cols]


def _unvech(vector: ch.Tensor, dims: int) -> ch.Tensor:
    rows, cols = ch.tril_indices(dims, dims)
    lower = ch.zeros(dims, dims, dtype=vector.dtype).index_put((rows, cols), vector)
    return lower + lower.T - ch.diag_embed(lower.diagonal())


class _ExactNLL:
    """The truncated NLL of a sample under a normal, from its moments."""

    def __init__(self, scenario: GaussianScenario, samples: ch.Tensor):
        samples = samples.double()
        self.dims = samples.size(1)
        self.first = samples.mean(0)
        self.second = samples.T @ samples / samples.size(0)
        self.normal = scenario.normal.double()
        self.offset = scenario.offset

    def __call__(self, theta: ch.Tensor) -> ch.Tensor:
        """Return the NLL at natural parameters (vech precision, h)."""
        precision = _unvech(theta[: -self.dims], self.dims)
        h = theta[-self.dims :]
        cholesky = ch.linalg.cholesky(precision)
        covariance = ch.cholesky_inverse(cholesky)
        loc = covariance @ h
        log_det = 2.0 * cholesky.diagonal().log().sum()
        scale = (self.normal @ covariance @ self.normal).sqrt()
        log_mass = ch.special.log_ndtr((self.normal @ loc - self.offset) / scale)
        return (
            0.5 * (precision * self.second).sum()
            - h @ self.first
            + 0.5 * h @ loc
            - 0.5 * log_det
            + 0.5 * self.dims * math.log(2.0 * math.pi)
            + log_mass
        )

    def value(self, theta: ch.Tensor) -> float:
        """Return the NLL, or inf where the precision is not positive definite."""
        try:
            return float(self(theta))
        except ch.linalg.LinAlgError:
            return math.inf


def _minimize(nll: _ExactNLL, theta: ch.Tensor) -> ch.Tensor:
    """Return the minimizer of a convex nll by damped Newton from theta."""
    for _ in range(_NEWTON_STEPS):
        gradient = ch.autograd.functional.jacobian(nll, theta)
        hessian = ch.autograd.functional.hessian(nll, theta)
        step = ch.linalg.solve(hessian, gradient)
        decrement = float(gradient @ step)
        if decrement < _DECREMENT_TOL:
            break
        current, size = nll.value(theta), 1.0
        while nll.value(theta - size * step) > current - _ARMIJO * size * decrement:
            size /= 2.0
            if size < 1e-10:
                return theta
        theta = theta - size * step
    return theta

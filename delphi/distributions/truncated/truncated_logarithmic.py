# Author: pstefanou12@
"""Truncated logarithmic (log-series) distribution."""

from collections.abc import Callable
from typing import Optional

import torch as ch
import torch.nn

from delphi.configs import base
from delphi.configs.distributions.truncated import (
    exponential_family as exponential_family_configs,
)
from delphi.distributions.truncated import truncated_exponential_family_distributions
from delphi.probability.exponential_family import logarithmic

# Halvings of (0, 1) for the MLE, which leave an error below float64's.
BISECTION_STEPS = 60


class TruncatedLogarithmic(
    truncated_exponential_family_distributions.TruncatedExponentialFamilyDistribution
):
    """Model for truncated logarithmic distributions."""

    family = logarithmic.Logarithmic
    defaults = exponential_family_configs.TruncatedExponentialFamilyDistributionConfig
    estimate_suffixes = ("probs_",)

    def __init__(
        self,
        phi: Optional[Callable],
        alpha: Optional[float] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize TruncatedLogarithmic.

        Args:
            phi: Truncation set oracle; None learns it from the sample.
            alpha: Survival probability lower bound.
            hyperparameters: Config overrides, as a mapping or a config.
            generator: The source of the fit's randomness; None draws
                from torch's default generator.
        """
        super().__init__(
            phi, alpha, hyperparameters=hyperparameters, generator=generator
        )

    def _calc_emp_model(self):
        """Initialize theta at the MLE, the probs whose mean is the sample's.

        The mean ``-p / ((1 - p) log(1 - p))`` increases in p but has no
        closed-form inverse, so it is bisected.
        """
        sample_mean = self.train_loader_.dataset.S.mean(0)
        low, high = ch.zeros_like(sample_mean), ch.ones_like(sample_mean)
        for _ in range(BISECTION_STEPS):
            probs = (low + high) / 2.0
            mean = logarithmic.Logarithmic(ch.log(probs), self.dims).mean
            low = ch.where(mean < sample_mean, probs, low)
            high = ch.where(mean < sample_mean, high, probs)
        self.emp_theta = logarithmic.Logarithmic.to_natural((low + high) / 2.0)
        self.register_parameter("theta", torch.nn.Parameter(self.emp_theta.clone()))

    def _constraints(self, theta):
        """Clamp theta to be strictly negative, so the probs stay below one."""
        return ch.clamp(theta, max=-1e-6)

    def __str__(self):
        """Return a human-readable name for this distribution."""
        return "truncated logarithmic distribution"

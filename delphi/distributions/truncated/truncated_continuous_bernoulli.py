# Author: pstefanou12@
"""Truncated continuous Bernoulli distribution."""

from collections.abc import Callable
from typing import Optional

import torch as ch
import torch.nn

from delphi.configs import base
from delphi.configs.distributions.truncated import (
    exponential_family as exponential_family_configs,
)
from delphi.distributions.truncated import truncated_exponential_family_distributions
from delphi.probability.exponential_family import continuous_bernoulli


class TruncatedContinuousBernoulli(
    truncated_exponential_family_distributions.TruncatedExponentialFamilyDistribution
):
    """Model for truncated continuous Bernoulli distributions."""

    family = continuous_bernoulli.ContinuousBernoulli
    defaults = exponential_family_configs.WarmStartedExponentialFamilyDistributionConfig
    estimate_suffixes = ("probs_",)

    def __init__(
        self,
        phi: Optional[Callable],
        alpha: Optional[float] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize TruncatedContinuousBernoulli.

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
        """Start at ``logit(mean)``, refined by the warm start.

        The mean is not ``probs`` here, but lies on the same side of 0.5.
        """
        mean = self.train_loader_.dataset.S.mean(0).clamp(1e-3, 1 - 1e-3)
        self.emp_theta = continuous_bernoulli.ContinuousBernoulli.to_natural(mean)
        self.register_parameter("theta", torch.nn.Parameter(self.emp_theta.clone()))

    def __str__(self):
        """Return a human-readable name for this distribution."""
        return "truncated continuous bernoulli distribution"

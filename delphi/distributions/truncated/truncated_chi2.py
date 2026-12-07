# Author: pstefanou12@
"""Truncated chi-squared distribution."""

from collections.abc import Callable
from typing import Optional

import torch as ch
import torch.nn

from delphi.configs import base
from delphi.configs.distributions.truncated import (
    exponential_family as exponential_family_configs,
)
from delphi.distributions.truncated import truncated_exponential_family_distributions
from delphi.probability.exponential_family import chi2


class TruncatedChi2(
    truncated_exponential_family_distributions.TruncatedExponentialFamilyDistribution
):
    """Model for truncated chi-squared distributions."""

    family = chi2.Chi2
    defaults = exponential_family_configs.WarmStartedExponentialFamilyDistributionConfig
    estimate_suffixes = ("df_",)

    def __init__(
        self,
        phi: Optional[Callable],
        alpha: Optional[float] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize TruncatedChi2.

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
        """Start at the moment estimate ``df = mean``, refined by the warm start."""
        mean = self.train_loader_.dataset.S.mean(0)
        self.emp_theta = chi2.Chi2.to_natural(mean.clamp(min=1e-3))
        self.register_parameter("theta", torch.nn.Parameter(self.emp_theta.clone()))

    def _constraints(self, theta):
        """Clamp theta above -1, so the degrees of freedom are positive."""
        return ch.clamp(theta, min=-1.0 + 1e-6)

    def __str__(self):
        """Return a human-readable name for this distribution."""
        return "truncated chi-squared distribution"

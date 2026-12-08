# Author: pstefanou12@
"""Truncated Rayleigh distribution."""

from collections.abc import Callable
from typing import Optional

import torch as ch
import torch.nn

from delphi.configs import base
from delphi.configs.distributions.truncated import (
    exponential_family as exponential_family_configs,
)
from delphi.distributions.truncated import truncated_exponential_family_distributions
from delphi.probability.exponential_family import rayleigh


class TruncatedRayleigh(
    truncated_exponential_family_distributions.TruncatedExponentialFamilyDistribution
):
    """Model for truncated Rayleigh distributions."""

    family = rayleigh.Rayleigh
    defaults = exponential_family_configs.TruncatedExponentialFamilyDistributionConfig
    estimate_suffixes = ("scale_",)

    def __init__(
        self,
        phi: Optional[Callable],
        alpha: Optional[float] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize TruncatedRayleigh.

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
        """Initialize theta at the MLE scale ``sqrt(mean(x^2) / 2)``."""
        dataset_s = self.train_loader_.dataset.S
        self.emp_theta = rayleigh.Rayleigh.to_natural(
            ch.sqrt((dataset_s**2).mean(0) / 2.0)
        )
        self.register_parameter("theta", torch.nn.Parameter(self.emp_theta.clone()))

    def _constraints(self, theta):
        """Clamp theta to be strictly negative, so the scale is real."""
        return ch.clamp(theta, max=-1e-6)

    def __str__(self):
        """Return a human-readable name for this distribution."""
        return "truncated rayleigh distribution"

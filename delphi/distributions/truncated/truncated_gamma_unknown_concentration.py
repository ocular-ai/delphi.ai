# Author: pstefanou12@
"""Truncated Gamma distribution with unknown shape."""

from collections.abc import Callable
from typing import Optional

import torch as ch
import torch.nn

from delphi.configs import base
from delphi.configs.distributions.truncated import (
    gamma_unknown_concentration as gamma_unknown_concentration_configs,
)
from delphi.distributions.truncated import truncated_exponential_family_distributions
from delphi.probability.exponential_family import gamma_unknown_concentration


class TruncatedGammaUnknownConcentration(
    truncated_exponential_family_distributions.TruncatedExponentialFamilyDistribution
):
    """Model for truncated Gamma distributions with unknown shape and rate."""

    family = gamma_unknown_concentration.GammaUnknownConcentration
    defaults = (
        gamma_unknown_concentration_configs.TruncatedGammaUnknownConcentrationConfig
    )
    estimate_suffixes = ("concentration_", "rate_")
    # Each coordinate's shape and rate are coupled.
    independent_coordinates = False

    def __init__(
        self,
        phi: Optional[Callable],
        alpha: Optional[float] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize TruncatedGammaUnknownConcentration.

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
        """Start at the moment estimate, refined by the warm start."""
        dataset_s = self.train_loader_.dataset.S
        mean, var = dataset_s.mean(0), dataset_s.var(0)
        self.emp_theta = (
            gamma_unknown_concentration.GammaUnknownConcentration.to_natural(
                ch.cat([mean**2 / var, mean / var]).clamp(min=1e-3)
            )
        )
        self.register_parameter("theta", torch.nn.Parameter(self.emp_theta.clone()))

    def _constraints(self, theta):
        """Keep the shape positive and the negated rate negative."""
        return ch.cat(
            [
                theta[: self.dims].clamp(min=-1.0 + 1e-6),
                theta[self.dims :].clamp(max=-1e-6),
            ]
        )

    def __str__(self):
        """Return a human-readable name for this distribution."""
        return "truncated gamma distribution with unknown shape"

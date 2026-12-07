# Author: pstefanou12@
"""Truncated Weibull Distribution."""

from collections.abc import Callable
from functools import partial
from typing import Optional

import torch as ch
import torch.nn

from delphi.configs import base
from delphi.configs.distributions.truncated import (
    exponential_family as exponential_family_configs,
)
from delphi.distributions.truncated import truncated_exponential_family_distributions
from delphi.probability.exponential_family import weibull


class TruncatedWeibull(
    truncated_exponential_family_distributions.TruncatedExponentialFamilyDistribution
):
    """Model for truncated Weibull distributions to be passed into trainer.

    Attributes:
        concentration (ch.Tensor): Known shape, one per coordinate.
    """

    defaults = exponential_family_configs.TruncatedExponentialFamilyDistributionConfig
    estimate_suffixes = ("scale_",)

    def __init__(
        self,
        phi: Optional[Callable],
        concentration: ch.Tensor,
        alpha: Optional[float] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        """Initialize TruncatedWeibull.

        Args:
            phi: Truncation set oracle; None learns it from the sample.
            alpha: Survival probability lower bound.
            concentration: Known shape, one per coordinate.
            hyperparameters: Config overrides, as a mapping or a config.
            generator: The source of the fit's randomness; None draws
                from torch's default generator.
        """
        super().__init__(
            phi, alpha, hyperparameters=hyperparameters, generator=generator
        )
        self.concentration = concentration

    def _build_distribution(self):
        """Bind the known shape into the distribution and its statistic.

        Returns:
            The Weibull factory and sufficient statistic, both closed over the shape.
        """
        return (
            partial(weibull.Weibull, self.concentration),
            partial(weibull.Weibull.calc_suff_stat, self.concentration),
        )

    def _calc_emp_model(self):
        """Initialize theta at the natural parameter corresponding to the empirical scale."""
        dataset_s = self.train_loader_.dataset.S  # pylint: disable=invalid-name
        # MLE: scale^k = mean(x^k), so scale = mean(x^k)^(1/k).
        emp_scale = self.calc_suff_stat(dataset_s).mean(0).pow(1.0 / self.concentration)
        self.emp_theta = weibull.Weibull.to_natural(self.concentration, emp_scale)
        self.register_parameter("theta", torch.nn.Parameter(self.emp_theta.clone()))

    def _constraints(self, theta):
        """Clamp theta to be strictly negative."""
        return ch.clamp(theta, max=-1e-6)

    def _canonical(self, theta: ch.Tensor) -> tuple[ch.Tensor, ...]:
        """Return the scale, which the known shape enters."""
        return (weibull.Weibull.to_canonical(self.concentration, theta),)

    def __str__(self):
        """Return a human-readable name for this distribution."""
        return "truncated weibull distribution"

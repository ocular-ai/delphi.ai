# Author: pstefanou12@
"""Truncated Gumbel distribution with known scale."""

from collections.abc import Callable
import functools
from typing import Optional

import torch as ch
import torch.nn

from delphi.configs import base
from delphi.configs.distributions.truncated import gumbel as gumbel_configs
from delphi.distributions.truncated import truncated_exponential_family_distributions
from delphi.probability.exponential_family import gumbel


class TruncatedGumbel(
    truncated_exponential_family_distributions.TruncatedExponentialFamilyDistribution
):
    """Model for truncated Gumbel distributions with known scale.

    Attributes:
        scale (ch.Tensor): Known scale, one per coordinate.
    """

    defaults = gumbel_configs.TruncatedGumbelConfig
    estimate_suffixes = ("loc_",)

    def __init__(
        self,
        phi: Optional[Callable],
        scale: ch.Tensor,
        alpha: Optional[float] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        """Initialize TruncatedGumbel.

        Args:
            phi: Truncation set oracle; None learns it from the sample.
            scale: Known scale, one per coordinate.
            alpha: Survival probability lower bound.
            hyperparameters: Config overrides, as a mapping or a config.
            generator: The source of the fit's randomness; None draws
                from torch's default generator.
        """
        super().__init__(
            phi, alpha, hyperparameters=hyperparameters, generator=generator
        )
        self.scale = scale

    def _build_distribution(self):
        """Bind the known scale into the distribution and its statistic."""
        return (
            functools.partial(gumbel.Gumbel, self.scale),
            functools.partial(gumbel.Gumbel.calc_suff_stat, self.scale),
        )

    def _calc_emp_model(self):
        """Initialize theta at the MLE, ``-1 / mean(exp(-x / scale))``."""
        dataset_s = self.train_loader_.dataset.S
        self.emp_theta = -1.0 / self.calc_suff_stat(dataset_s).mean(0)
        self.register_parameter("theta", torch.nn.Parameter(self.emp_theta.clone()))

    def _constraints(self, theta):
        """Clamp theta to be strictly negative, so the loc is real."""
        return ch.clamp(theta, max=-1e-6)

    def _canonical(self, theta: ch.Tensor) -> tuple[ch.Tensor, ...]:
        """Return the loc, which the known scale enters."""
        return (gumbel.Gumbel.to_canonical(self.scale, theta),)

    def __str__(self):
        """Return a human-readable name for this distribution."""
        return "truncated gumbel distribution"

# Author: pstefanou12@
"""Truncated binomial distribution with known trials."""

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
from delphi.probability.exponential_family import binomial


class TruncatedBinomial(
    truncated_exponential_family_distributions.TruncatedExponentialFamilyDistribution
):
    """Model for truncated binomial distributions with known trials.

    Attributes:
        total_count (ch.Tensor): Known number of trials, one per coordinate.
    """

    defaults = exponential_family_configs.TruncatedExponentialFamilyDistributionConfig
    estimate_suffixes = ("probs_",)

    def __init__(
        self,
        phi: Optional[Callable],
        total_count: ch.Tensor,
        alpha: Optional[float] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        """Initialize TruncatedBinomial.

        Args:
            phi: Truncation set oracle; None learns it from the sample.
            total_count: Known number of trials, one per coordinate.
            alpha: Survival probability lower bound.
            hyperparameters: Config overrides, as a mapping or a config.
            generator: The source of the fit's randomness; None draws
                from torch's default generator.
        """
        super().__init__(
            phi, alpha, hyperparameters=hyperparameters, generator=generator
        )
        self.total_count = total_count

    def _build_distribution(self):
        """Bind the known trials into the distribution."""
        return (
            partial(binomial.Binomial, self.total_count),
            binomial.Binomial.calc_suff_stat,
        )

    def _calc_emp_model(self):
        """Initialize theta at the MLE ``logit(mean / total_count)``."""
        mean = self.train_loader_.dataset.S.mean(0)
        # A coordinate pinned to 0 or total_count would give an infinite logit.
        emp = (mean / self.total_count).clamp(1e-6, 1 - 1e-6)
        self.emp_theta = binomial.Binomial.to_natural(emp)
        self.register_parameter("theta", torch.nn.Parameter(self.emp_theta.clone()))

    def _canonical(self, theta: ch.Tensor) -> tuple[ch.Tensor, ...]:
        """Return the canonical estimate theta encodes."""
        return (binomial.Binomial.to_canonical(theta),)

    def __str__(self):
        """Return a human-readable name for this distribution."""
        return "truncated binomial distribution"

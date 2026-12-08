# Author: pstefanou12@
"""Truncated multinomial distribution with known trials."""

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
from delphi.probability.exponential_family import multinomial


class TruncatedMultinomial(
    truncated_exponential_family_distributions.TruncatedExponentialFamilyDistribution
):
    """Model for truncated multinomial distributions with known trials.

    Attributes:
        total_count (int): Known number of trials.
    """

    # The categories share one normalizer, so they are coupled.
    independent_coordinates = False
    defaults = exponential_family_configs.TruncatedExponentialFamilyDistributionConfig
    estimate_suffixes = ("probs_",)

    def __init__(
        self,
        phi: Optional[Callable],
        total_count: int,
        alpha: Optional[float] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        """Initialize TruncatedMultinomial.

        Args:
            phi: Truncation set oracle; None learns it from the sample.
            total_count: Known number of trials.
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
        return partial(
            multinomial.Multinomial, self.total_count
        ), multinomial.Multinomial.calc_suff_stat

    def _calc_emp_model(self):
        """Initialize theta at the MLE ``probs = mean(counts) / total_count``."""
        dataset_s = self.train_loader_.dataset.S
        # A category never observed would give an infinite log-ratio.
        probs = (dataset_s.mean(0) / self.total_count).clamp(min=1e-6)
        self.emp_theta = multinomial.Multinomial.to_natural(probs / probs.sum())
        self.register_parameter("theta", torch.nn.Parameter(self.emp_theta.clone()))

    def _canonical(self, theta: ch.Tensor) -> tuple[ch.Tensor, ...]:
        """Return the canonical estimate theta encodes."""
        return (multinomial.Multinomial.to_canonical(theta),)

    def __str__(self):
        """Return a human-readable name for this distribution."""
        return "truncated multinomial distribution"

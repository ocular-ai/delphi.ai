# Author: pstefanou12@
"""Truncated normal distribution with oracle access (known truncation set)."""

from collections.abc import Callable
from typing import ClassVar, Optional

import torch as ch

from delphi.base import papers
from delphi.configs import base
from delphi.distributions.truncated import known_truncated_multivariate_normal


class TruncatedNormal(
    known_truncated_multivariate_normal.KnownTruncationMultivariateNormal
):
    """Truncated normal distribution with unknown variance."""

    references: ClassVar[tuple[papers.Paper, ...]] = (papers.KTZ19,)

    estimate_suffixes = ("loc_", "scale_")

    def __init__(
        self,
        phi: Optional[Callable],
        alpha: Optional[float] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize TruncatedNormal.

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

    @property
    def best_scale_(self):
        """Return the best standard deviation estimate, as torch.Normal's scale."""
        return self.best_covariance_matrix_.diagonal().sqrt()

    @property
    def final_scale_(self):
        """Return the final standard deviation estimate, as torch.Normal's scale."""
        return self.final_covariance_matrix_.diagonal().sqrt()

    @property
    def ema_scale_(self):
        """Return the EMA standard deviation estimate, as torch.Normal's scale."""
        return self.ema_covariance_matrix_.diagonal().sqrt()

    @property
    def avg_scale_(self):
        """Return the averaged standard deviation estimate, as torch.Normal's scale."""
        return self.avg_covariance_matrix_.diagonal().sqrt()

    def __str__(self):
        """Return a human-readable name for this distribution."""
        return "truncated normal distribution"

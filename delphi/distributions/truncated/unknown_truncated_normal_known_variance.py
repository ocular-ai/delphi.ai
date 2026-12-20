# Author: pstefanou12@
"""Univariate normal with known variance, truncated to an unknown set."""

from typing import Optional

import torch as ch

from delphi.configs import base
from delphi.distributions.truncated import (
    unknown_truncated_multivariate_normal_known_covariance,
)


class UnknownTruncationNormalKnownVariance(
    unknown_truncated_multivariate_normal_known_covariance.UnknownTruncationMultivariateNormalKnownCovariance
):
    """Mean of a normal with known variance truncated to an unknown set."""

    def __init__(
        self,
        covariance_matrix: ch.Tensor,
        alpha: Optional[float] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize UnknownTruncationNormalKnownVariance.

        Args:
            covariance_matrix: Known variance as a 1x1 matrix.
            alpha: Survival mass of the set in (0, 1), if known.
            hyperparameters: Config overrides, as a mapping or a config.
            generator: The source of the fit's randomness; None draws
                from torch's default generator.
        """
        super().__init__(
            covariance_matrix,
            alpha,
            hyperparameters=hyperparameters,
            generator=generator,
        )

    def __str__(self):
        """Return a human-readable name for this distribution."""
        return "normal distribution with known variance under unknown truncation"

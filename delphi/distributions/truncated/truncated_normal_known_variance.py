# Author: pstefanou12@
"""Truncated normal distribution with known variance."""

from collections.abc import Callable
from typing import Optional

import torch as ch

from delphi.configs import base
from delphi.distributions.truncated import (
    known_truncated_multivariate_normal_known_covariance,
)


class TruncatedNormalKnownVariance(
    known_truncated_multivariate_normal_known_covariance.KnownTruncationMultivariateNormalKnownCovariance
):
    """Truncated normal distribution with known variance."""

    estimate_suffixes = ("loc_",)

    def __init__(
        self,
        phi: Optional[Callable],
        covariance_matrix: ch.Tensor,
        alpha: Optional[float] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize TruncatedNormalKnownVariance.

        Args:
            phi: Truncation set oracle; None learns it from the sample.
            alpha: Survival probability lower bound.
            covariance_matrix: Known variance as a 1×1 matrix.
            hyperparameters: Config overrides, as a mapping or a config.
            generator: The source of the fit's randomness; None draws
                from torch's default generator.
        """
        super().__init__(
            phi,
            covariance_matrix,
            alpha,
            hyperparameters=hyperparameters,
            generator=generator,
        )

    def __str__(self):
        """Return a human-readable name for this distribution."""
        return "truncated normal distribution known variance"

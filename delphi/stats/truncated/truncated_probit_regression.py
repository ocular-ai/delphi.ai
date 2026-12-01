# Author: pstefanou12@
"""Truncated probit regression: Gaussian latent noise."""

from delphi.sampling.moments import latent
from delphi.stats.truncated import losses
from delphi.stats.truncated.truncated_binary_regression import (
    TruncatedBinaryRegression,
)


class TruncatedProbitRegression(TruncatedBinaryRegression):
    """Truncated probit regression, ``y = 1{w^T x + b + e >= 0}``, ``e ~ N(0, 1)``.

    Observed only where ``phi`` admits the latent; see
    ``TruncatedBinaryRegression``.
    """

    noise = latent.GAUSSIAN_NOISE
    loss = losses.TruncatedProbitNLL

    def __str__(self):
        """Return a human-readable name for this model."""
        return "truncated probit regression"

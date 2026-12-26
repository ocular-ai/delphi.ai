# Author: pstefanou12@
"""Truncated probit regression: Gaussian latent noise."""

from delphi.stats.truncated import losses, sampling, truncated_binary_regression


class TruncatedProbitRegression(truncated_binary_regression.TruncatedBinaryRegression):
    """Truncated probit regression, ``y = 1{w^T x + b + e >= 0}``, ``e ~ N(0, 1)``.

    Observed only where ``phi`` admits the latent; see
    ``TruncatedBinaryRegression``.
    """

    noise = sampling.GAUSSIAN_NOISE
    loss_function = losses.TruncatedProbitNLL

    def __str__(self):
        """Return a human-readable name for this model."""
        return "truncated probit regression"

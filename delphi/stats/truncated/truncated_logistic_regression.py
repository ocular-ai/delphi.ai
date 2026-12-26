# Author: pstefanou12@
"""Truncated logistic regression: logistic latent noise."""

from delphi.stats.truncated import losses, sampling, truncated_binary_regression


class TruncatedLogisticRegression(
    truncated_binary_regression.TruncatedBinaryRegression
):
    """Truncated logistic regression, ``y = 1{w^T x + b + e >= 0}``.

    ``e ~ Logistic(0, 1)``, observed only where ``phi`` admits the latent;
    see ``TruncatedBinaryRegression``.
    """

    noise = sampling.LOGISTIC_NOISE
    loss_function = losses.TruncatedBCE

    def __str__(self):
        """Return a human-readable name for this model."""
        return "truncated logistic regression"

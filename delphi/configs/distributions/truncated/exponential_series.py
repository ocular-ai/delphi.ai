# Author: pstefanou12@
"""Configuration model for the truncated exponential series."""

from delphi.configs.distributions.truncated.exponential_family import (
    TruncatedExponentialFamilyDistributionConfig,
)


class TruncatedExponentialSeriesConfig(TruncatedExponentialFamilyDistributionConfig):
    """Configuration for the truncated exponential series."""

    # The NLL is convex in the coefficients, and the Fisher-scheduled SGD
    # default needs thousands of steps where Newton needs tens.
    optimizer: str = "newton"

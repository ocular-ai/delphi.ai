# Author: pstefanou12@
"""Configuration model for the truncated PDF."""

from typing import Literal

from delphi.configs.distributions.truncated.exponential_family import (
    TruncatedExponentialFamilyDistributionConfig,
)


class TruncatedPDFConfig(TruncatedExponentialFamilyDistributionConfig):
    """Configuration for the truncated PDF."""

    # High-degree polynomials extrapolate from small differences in their
    # coefficients, which float32 rounds away.
    dtype: Literal["float32", "float64"] = "float64"
    # Measured against PSGD on the 1-d window case: as accurate, 10-100x
    # faster, and fewer fits lost to iterates leaving S.
    optimizer: str = "newton"

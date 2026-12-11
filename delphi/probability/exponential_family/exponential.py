# Author: pstefanou12@
"""Exponential distribution in natural parameterization."""

from typing import Optional

import torch as ch
import torch.distributions

from delphi.probability.exponential_family import exponential_family_distribution


class Exponential(
    exponential_family_distribution.ExponentialFamilyDistribution,
    torch.distributions.Exponential,
):
    """Exponential distribution parameterized by natural parameters."""

    def __init__(
        self, theta: ch.Tensor, dims: int, *, validate_args: Optional[bool] = None
    ):
        """Initialize with natural parameter theta and dimension."""
        self.dims = dims
        lambda_ = -theta
        super().__init__(lambda_, validate_args=validate_args)

    @staticmethod
    def calc_suff_stat(x: ch.Tensor) -> ch.Tensor:
        """Return sufficient statistics for exponential distribution."""
        return x

    @staticmethod
    def to_natural(theta: ch.Tensor) -> ch.Tensor:
        """Convert canonical rate parameter to natural form."""
        return -theta

    @staticmethod
    def to_canonical(theta: ch.Tensor) -> ch.Tensor:
        """Convert natural parameters to canonical rate parameter."""
        return -theta

    def log_prob(self, value: ch.Tensor) -> ch.Tensor:
        """Compute summed log probability over all dimensions."""
        result = super().log_prob(value)
        return result.sum(-1)

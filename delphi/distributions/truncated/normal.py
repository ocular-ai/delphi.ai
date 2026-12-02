# Author: pstefanou12@
"""A normal distribution conditioned on a set."""

from collections.abc import Callable
from typing import Optional

import torch as ch

from delphi.distributions.exponential_family import normal as exponential_family_normal
from delphi.distributions.truncated.truncated import Truncated
import delphi.oracle


class Normal(Truncated, exponential_family_normal.Normal):
    """A normal in natural parameterization, conditioned on a set.

    Samples a ``delphi.oracle.Box`` exactly by inverse CDF, and any other
    set by rejection.
    """

    def __init__(
        self,
        theta: ch.Tensor,
        phi: Callable,
        hyperparameters: Optional[dict] = None,
    ):
        """Initialize the truncated normal.

        Args:
            theta: Natural parameter ``[-1 / (2 variance), loc / variance]``.
            phi: Set oracle, returning a boolean mask over a batch.
            hyperparameters: Overrides of ``RejectionSamplingConfig``.
        """
        super().__init__(phi, theta, hyperparameters=hyperparameters)

    def _technique(self) -> Callable[[int], ch.Tensor]:
        if isinstance(self.phi, delphi.oracle.Box):
            return self.inverse_cdf_sample
        return super()._technique()

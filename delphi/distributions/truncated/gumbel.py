# Author: pstefanou12@
"""A Gumbel distribution conditioned on a set."""

from collections.abc import Callable
from typing import Optional, Union

import torch as ch

from delphi.distributions.exponential_family import gumbel as exponential_family_gumbel
from delphi.distributions.truncated.truncated import Truncated
import delphi.oracle


class Gumbel(Truncated, exponential_family_gumbel.Gumbel):
    """A Gumbel with known scale in natural parameterization, on a set.

    Samples a ``delphi.oracle.Box`` exactly by inverse CDF, and any other
    set by rejection.
    """

    def __init__(
        self,
        scale: Union[ch.Tensor, float],
        theta: ch.Tensor,
        dims: int,
        phi: Callable,
        hyperparameters: Optional[dict] = None,
    ):
        """Initialize the truncated Gumbel.

        Args:
            scale: The known scale.
            theta: Natural parameter ``-exp(loc / scale)``.
            dims: Dimension of a sample.
            phi: Set oracle, returning a boolean mask over a batch.
            hyperparameters: Overrides of ``RejectionSamplingConfig``.
        """
        super().__init__(phi, scale, theta, dims, hyperparameters=hyperparameters)

    def _technique(self) -> Callable[[int], ch.Tensor]:
        if isinstance(self.phi, delphi.oracle.Box):
            return self.inverse_cdf_sample
        return super()._technique()

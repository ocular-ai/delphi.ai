# Author: pstefanou12@
"""A Gumbel distribution conditioned on a set."""

from collections.abc import Callable
from typing import Optional, Union

import torch as ch

from delphi.configs import base
from delphi.distributions.exponential_family import gumbel as exponential_family_gumbel
from delphi.distributions.truncated import truncated
from delphi.distributions.truncated.truncated import Truncated


class Gumbel(Truncated, exponential_family_gumbel.Gumbel):
    """A Gumbel with known scale in natural parameterization, on a set.

    Supports rejection and inverse transform sampling.
    """

    samplers = (truncated.Sampler.REJECTION, truncated.Sampler.INVERSE_TRANSFORM)

    def __init__(
        self,
        scale: Union[ch.Tensor, float],
        theta: ch.Tensor,
        dims: int,
        phi: Optional[Callable] = None,
        sampler: Union[truncated.Sampler, str] = truncated.Sampler.REJECTION,
        hyperparameters: base.Hyperparameters = None,
    ):
        """Initialize the truncated Gumbel.

        Args:
            scale: The known scale.
            theta: Natural parameter ``-exp(loc / scale)``.
            dims: Dimension of a sample.
            phi: Set oracle, returning a boolean mask over a batch; None
                with ``Sampler.INVERSE_TRANSFORM`` makes its box the set.
            sampler: The sampler ``sample`` uses, from ``samplers``.
            hyperparameters: Overrides of the sampler's config.
        """
        super().__init__(
            phi, scale, theta, dims, sampler=sampler, hyperparameters=hyperparameters
        )

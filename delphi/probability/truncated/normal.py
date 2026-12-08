# Author: pstefanou12@
"""A normal distribution conditioned on a set."""

from collections.abc import Callable
from typing import Optional, Union

import torch as ch

from delphi.configs import base
from delphi.probability.exponential_family import normal as exponential_family_normal
from delphi.probability.truncated import truncated
from delphi.probability.truncated.truncated import Truncated


class Normal(Truncated, exponential_family_normal.Normal):
    """A normal in natural parameterization, conditioned on a set.

    Supports rejection and inverse transform sampling.
    """

    samplers = (truncated.Sampler.REJECTION, truncated.Sampler.INVERSE_TRANSFORM)

    def __init__(
        self,
        theta: ch.Tensor,
        phi: Optional[Callable] = None,
        sampler: Union[truncated.Sampler, str] = truncated.Sampler.REJECTION,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize the truncated normal.

        Args:
            theta: Natural parameter ``[-1 / (2 variance), loc / variance]``.
            phi: Set oracle, returning a boolean mask over a batch; None
                with ``Sampler.INVERSE_TRANSFORM`` makes its box the set.
            sampler: The sampler ``sample`` uses, from ``samplers``.
            hyperparameters: Overrides of the sampler's config.
            generator: The source of ``sample``'s draws; None draws from
                torch's default generator.
        """
        super().__init__(
            phi,
            theta,
            sampler=sampler,
            hyperparameters=hyperparameters,
            generator=generator,
        )

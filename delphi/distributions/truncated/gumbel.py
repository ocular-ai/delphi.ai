# Author: pstefanou12@
"""A Gumbel distribution conditioned on a set."""

from collections.abc import Callable
from typing import Optional, Union

import torch as ch

from delphi.distributions.exponential_family import gumbel as exponential_family_gumbel
from delphi.distributions.truncated.truncated import Truncated


class Gumbel(Truncated, exponential_family_gumbel.Gumbel):
    """A Gumbel with known scale in natural parameterization, on a set.

    Supports the ``"rejection"`` and ``"inverse_transform"`` samplers.
    """

    samplers = ("rejection", "inverse_transform")

    def __init__(
        self,
        scale: Union[ch.Tensor, float],
        theta: ch.Tensor,
        dims: int,
        phi: Optional[Callable] = None,
        sampler: str = "rejection",
        hyperparameters: Optional[dict] = None,
    ):
        """Initialize the truncated Gumbel.

        Args:
            scale: The known scale.
            theta: Natural parameter ``-exp(loc / scale)``.
            dims: Dimension of a sample.
            phi: Set oracle, returning a boolean mask over a batch; None
                with ``"inverse_transform"`` makes its box the set.
            sampler: ``"rejection"`` or ``"inverse_transform"``.
            hyperparameters: Overrides of the sampler's config.
        """
        super().__init__(
            phi, scale, theta, dims, sampler=sampler, hyperparameters=hyperparameters
        )

# Author: pstefanou12@
"""A normal distribution conditioned on a set."""

from collections.abc import Callable
from typing import Optional

import torch as ch

from delphi.distributions.exponential_family import normal as exponential_family_normal
from delphi.distributions.truncated.truncated import Truncated


class Normal(Truncated, exponential_family_normal.Normal):
    """A normal in natural parameterization, conditioned on a set.

    Supports the ``"rejection"`` and ``"inverse_transform"`` samplers.
    """

    samplers = ("rejection", "inverse_transform")

    def __init__(
        self,
        theta: ch.Tensor,
        phi: Optional[Callable] = None,
        sampler: str = "rejection",
        hyperparameters: Optional[dict] = None,
    ):
        """Initialize the truncated normal.

        Args:
            theta: Natural parameter ``[-1 / (2 variance), loc / variance]``.
            phi: Set oracle, returning a boolean mask over a batch; None
                with ``"inverse_transform"`` makes its box the set.
            sampler: ``"rejection"`` or ``"inverse_transform"``.
            hyperparameters: Overrides of the sampler's config.
        """
        super().__init__(phi, theta, sampler=sampler, hyperparameters=hyperparameters)

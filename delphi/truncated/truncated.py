# Author: pstefanou12@
"""A distribution restricted to a set."""

from collections.abc import Callable, Sequence
from typing import Optional

import torch as ch
import torch.distributions

from delphi.sampling import rejection


class Truncated(torch.distributions.Distribution):
    """A base distribution conditioned on a set.

    Sampling is delegated to a strategy, so any torch distribution, including
    the ``delphi.exponential_family`` ones, can be truncated and the algorithm
    swapped without a wrapper per distribution. ``log_prob`` is not
    implemented: it needs the mass of the set.

    Attributes:
        base: The distribution before truncation.
        phi: Set oracle, returning a boolean mask over a batch (n, d).
        sampler: Strategy with ``sample(dist, phi, num_samples)``.
    """

    arg_constraints: dict = {}

    def __init__(
        self,
        base: torch.distributions.Distribution,
        phi: Callable,
        sampler: Optional[rejection.RejectionSampler] = None,
        validate_args: Optional[bool] = None,
    ):
        """Initialize the truncated distribution.

        Args:
            base: Distribution to truncate.
            phi: Set oracle, returning a boolean mask over a batch (n, d).
            sampler: Sampler strategy; defaults to ``RejectionSampler()``.
            validate_args: Whether to validate arguments, as in torch.
        """
        self.base = base
        self.phi = phi
        self.sampler = sampler or rejection.RejectionSampler()
        super().__init__(
            batch_shape=base.batch_shape,
            event_shape=base.event_shape,
            validate_args=validate_args,
        )

    def sample(self, sample_shape: Sequence[int] = ()) -> ch.Tensor:
        """Draw samples from the base distribution inside the set.

        Args:
            sample_shape: Leading shape of the draws.

        Returns:
            Samples shaped ``sample_shape + batch_shape + event_shape``.
        """
        num_samples = ch.Size(sample_shape).numel()
        draws = self.sampler.sample(self.base, self.phi, num_samples)
        return draws.reshape(*sample_shape, *draws.shape[1:])

# Author: pstefanou12@
"""The abstract base of distributions conditioned on a set."""

import abc
from collections.abc import Callable, Sequence
from typing import Optional

import torch as ch
import torch.distributions

from delphi.sampling import rejection


class Truncated(torch.distributions.Distribution, abc.ABC):
    """A distribution conditioned on a set.

    Each subclass builds the distribution before truncation, and may add a
    technique that samples its family exactly. ``sample`` is the public API
    and picks the technique; the base offers rejection sampling, which works
    for any distribution. ``log_prob`` is not implemented: it needs the mass
    of the set.

    Attributes:
        dist: The distribution before truncation.
        phi: Set oracle, returning a boolean mask over a batch (n, d).
        mass_: Estimated ``P(x in S)`` under dist from the last draw; None
            before the first.
    """

    arg_constraints: dict = {}

    @abc.abstractmethod
    def __init__(
        self,
        dist: torch.distributions.Distribution,
        phi: Callable,
        validate_args: Optional[bool] = None,
    ):
        """Initialize the truncated distribution.

        Args:
            dist: Distribution to truncate.
            phi: Set oracle, returning a boolean mask over a batch (n, d).
            validate_args: Whether to validate arguments, as in torch.
        """
        self.dist = dist
        self.phi = phi
        self.mass_: Optional[float] = None
        super().__init__(
            batch_shape=dist.batch_shape,
            event_shape=dist.event_shape,
            validate_args=validate_args,
        )

    def sample(self, sample_shape: Sequence[int] = ()) -> ch.Tensor:
        """Draw samples from dist inside the set.

        Args:
            sample_shape: Leading shape of the draws.

        Returns:
            Samples shaped ``sample_shape + batch_shape + event_shape``.

        Raises:
            errors.SamplingBudgetExceeded: If dist puts almost no mass on
                the set.
        """
        draws = self.rejection_sample(ch.Size(sample_shape).numel())
        return draws.reshape(*sample_shape, *draws.shape[1:])

    def rejection_sample(self, num_samples: int) -> ch.Tensor:
        """Draw exactly num_samples samples by rejection, and set mass_.

        Args:
            num_samples: Number of samples to return.

        Returns:
            Samples shaped (num_samples, ...).
        """
        samples, mass = rejection.rejection_sample(self.dist, self.phi, num_samples)
        self.mass_ = float(mass)
        return samples[:num_samples]

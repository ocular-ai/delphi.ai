# Author: pstefanou12@
"""A distribution conditioned on a set."""

from collections.abc import Callable, Sequence
from typing import Optional

import torch as ch
import torch.distributions

from delphi.configs.sampling import rejection as rejection_configs
from delphi.sampling import rejection


class Truncated(torch.distributions.Distribution):
    """A distribution conditioned on a set.

    Wraps any torch distribution, including the ``delphi.distributions.exponential_family``
    ones. ``sample`` is the public API over the sampling techniques; a
    subclass may add one that samples its family exactly. ``log_prob`` is
    not implemented: it needs the mass of the set.

    Attributes:
        dist: The distribution before truncation.
        phi: Set oracle, returning a boolean mask over a batch (n, d).
        hyperparameters: The rejection sampling limits.
    """

    arg_constraints: dict = {}

    def __init__(
        self,
        dist: torch.distributions.Distribution,
        phi: Callable,
        hyperparameters: Optional[dict] = None,
        validate_args: Optional[bool] = None,
    ):
        """Initialize the truncated distribution.

        Args:
            dist: Distribution to truncate.
            phi: Set oracle, returning a boolean mask over a batch (n, d).
            hyperparameters: Overrides of ``RejectionSamplingConfig``.
            validate_args: Whether to validate arguments, as in torch.
        """
        self.dist = dist
        self.phi = phi
        self.hyperparameters = rejection_configs.RejectionSamplingConfig(
            **(hyperparameters or {})
        )
        self._mass: Optional[float] = None
        super().__init__(
            batch_shape=dist.batch_shape,
            event_shape=dist.event_shape,
            validate_args=validate_args,
        )

    @property
    def mass(self) -> Optional[float]:
        """Estimated ``P(x in S)`` under dist from the last draw, or None."""
        return self._mass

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
        """Draw exactly num_samples samples by rejection, and update mass.

        Args:
            num_samples: Number of samples to return.

        Returns:
            Samples shaped (num_samples, ...).
        """
        samples, mass = rejection.rejection_sample(
            self.dist, self.phi, num_samples, self.hyperparameters
        )
        self._mass = float(mass)
        return samples[:num_samples]

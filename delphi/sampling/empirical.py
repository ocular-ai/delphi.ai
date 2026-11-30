# Author: pstefanou12@
"""The empirical distribution of a pool of samples."""

from collections.abc import Sequence

import torch as ch
import torch.distributions


class Empirical(torch.distributions.Distribution):
    """Uniform distribution over the rows of a pool.

    Attributes:
        pool: Samples shaped (m, d).
    """

    has_rsample = False

    def __init__(self, pool: ch.Tensor):
        """Initialize the distribution.

        Args:
            pool: Samples shaped (m, d).
        """
        self.pool = pool
        super().__init__(
            batch_shape=ch.Size(),
            event_shape=pool.shape[1:],
            validate_args=False,
        )

    def sample(self, sample_shape: Sequence[int] = ()) -> ch.Tensor:
        """Draw rows of the pool uniformly with replacement.

        Args:
            sample_shape: Leading shape of the draws.

        Returns:
            Samples shaped ``sample_shape + (d,)`` on the pool's device.
        """
        index = ch.randint(
            self.pool.size(0), tuple(sample_shape), device=self.pool.device
        )
        return self.pool[index]

# Author: pstefanou12@
"""The empirical distribution of a set of samples."""

from collections.abc import Sequence
from typing import Optional

import torch as ch
import torch.distributions


class Empirical(torch.distributions.Distribution):
    """Uniform distribution over the rows of samples.

    The batch shape is empty and the event shape is ``samples.shape[1:]``,
    so ``samples`` is shaped ``(m, *event_shape)``.

    Attributes:
        samples: Support points shaped (m, *event_shape).
    """

    arg_constraints: dict = {}

    def __init__(self, samples: ch.Tensor, validate_args: Optional[bool] = None):
        """Initialize the distribution.

        Args:
            samples: Support points shaped (m, *event_shape).
            validate_args: Whether to validate arguments, as in torch.
        """
        self.samples = samples
        super().__init__(
            batch_shape=ch.Size(),
            event_shape=samples.shape[1:],
            validate_args=validate_args,
        )

    def sample(self, sample_shape: Sequence[int] = ()) -> ch.Tensor:
        """Draw rows of samples uniformly with replacement.

        Args:
            sample_shape: Leading shape of the draws.

        Returns:
            Draws shaped ``sample_shape + event_shape`` on the device of
            ``samples``.
        """
        index = ch.randint(
            self.samples.size(0), tuple(sample_shape), device=self.samples.device
        )
        return self.samples[index]

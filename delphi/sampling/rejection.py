# Author: pstefanou12@
"""Rejection sampling from a distribution restricted to a set."""

from collections.abc import Callable
from typing import Optional

import torch as ch
import torch.distributions

# Floors the block estimate so a run of rejections cannot ask for an
# unbounded draw, and caps any single block.
_MIN_ACCEPTANCE_RATE = 1e-3
_MAX_BLOCK = 100

# Below this acceptance rate the sampler gives up: a distribution putting so
# little mass on the set would otherwise run for hours instead of failing.
MIN_ACCEPTANCE = 1e-4


class SamplingBudgetExceeded(ValueError):
    """Raised when rejection sampling accepts too rarely to finish."""


def rejection_sample(
    dist: torch.distributions.Distribution, phi: Callable, num_samples: int
) -> tuple[ch.Tensor, ch.Tensor]:
    """Draw from dist and keep whatever falls inside the truncation set.

    The expected cost is one draw per ``p(S)`` accepted samples, so this
    degrades exactly where truncation is severe. Each block is sized from the
    acceptance rate seen so far: a fixed multiple wastes most of a draw when
    the survival mass is large, since at ``alpha = 0.36`` collecting 1000
    accepted samples needs roughly 2700 draws rather than 10000.

    Args:
        dist: Distribution to draw from.
        phi: Truncation set oracle, returning a boolean mask per sample.
        num_samples: Minimum number of samples to return.

    Returns:
        Tuple of (samples, survival mass), where the mass estimates
        ``P(x in S)`` under dist.

    Raises:
        SamplingBudgetExceeded: If ``num_samples / MIN_ACCEPTANCE`` draws
            pass without collecting ``num_samples``.
    """
    budget = num_samples / MIN_ACCEPTANCE
    accepted_samples = []
    num_sampled = 0
    num_accepted = 0
    block = num_samples
    while num_accepted < num_samples:
        drawn = dist.sample([block])
        accepted = drawn[phi(drawn).nonzero()[:, 0]]
        accepted_samples.append(accepted)
        num_accepted += accepted.size(0)
        num_sampled += block
        if num_accepted < num_samples and num_sampled >= budget:
            raise SamplingBudgetExceeded(
                f"accepted {num_accepted} of {num_sampled} draws, a rate of "
                f"{num_accepted / num_sampled:.2e}, below {MIN_ACCEPTANCE:g}: "
                "the distribution puts almost no mass on the truncation set."
            )
        if num_accepted < num_samples:
            rate = max(num_accepted / num_sampled, _MIN_ACCEPTANCE_RATE)
            block = min(
                int((num_samples - num_accepted) / rate) + 1,
                _MAX_BLOCK * num_samples,
            )
    return ch.cat(accepted_samples), ch.tensor([num_accepted / num_sampled])


class RejectionSampler:
    """Sampler strategy that rejection-samples a distribution onto a set.

    Attributes:
        mass_: Acceptance rate of the last call to sample, an estimate of
            ``P(x in S)`` under the distribution; None before the first call.
    """

    def __init__(self):
        """Initialize the sampler."""
        self.mass_: Optional[float] = None

    def sample(
        self,
        dist: torch.distributions.Distribution,
        phi: Callable,
        num_samples: int,
    ) -> ch.Tensor:
        """Draw exactly num_samples samples from dist inside the set.

        Args:
            dist: Distribution to draw from.
            phi: Set oracle, returning a boolean mask per sample.
            num_samples: Number of samples to return.

        Returns:
            Samples shaped (num_samples, ...).

        Raises:
            SamplingBudgetExceeded: If dist puts almost no mass on the set.
        """
        samples, mass = rejection_sample(dist, phi, num_samples)
        self.mass_ = float(mass)
        return samples[:num_samples]

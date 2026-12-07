# Author: pstefanou12@
"""Rejection sampling from a distribution restricted to a set."""

from collections.abc import Callable
from typing import Optional

import torch as ch
import torch.distributions

from delphi.base import errors
from delphi.configs.sampling import rejection as rejection_configs
from delphi.sampling import rng


def rejection_sample(
    dist: torch.distributions.Distribution,
    phi: Callable,
    num_samples: int,
    config: Optional[rejection_configs.RejectionSamplingConfig] = None,
    generator: Optional[ch.Generator] = None,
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
        config: The sampling limits; the defaults when None.
        generator: The source of the draws; None draws from torch's default
            generator.

    Returns:
        Tuple of (samples, survival mass), where the mass estimates
        ``P(x in S)`` under dist.

    Raises:
        errors.SamplingBudgetExceeded: If ``num_samples / min_acceptance``
            draws pass without collecting ``num_samples``.
    """
    config = config or rejection_configs.RejectionSamplingConfig()
    budget = num_samples / config.min_acceptance
    accepted_samples = []
    num_sampled = 0
    num_accepted = 0
    block = num_samples
    while num_accepted < num_samples:
        drawn = rng.sample(dist, [block], generator)
        accepted = drawn[phi(drawn).nonzero()[:, 0]]
        accepted_samples.append(accepted)
        num_accepted += accepted.size(0)
        num_sampled += block
        if num_accepted < num_samples and num_sampled >= budget:
            raise errors.SamplingBudgetExceeded(
                f"accepted {num_accepted} of {num_sampled} draws, a rate of "
                f"{num_accepted / num_sampled:.2e}, below {config.min_acceptance:g}: "
                "the distribution puts almost no mass on the truncation set."
            )
        if num_accepted < num_samples:
            rate = max(num_accepted / num_sampled, config.block_acceptance_floor)
            block = min(
                int((num_samples - num_accepted) / rate) + 1,
                config.max_block * num_samples,
            )
    return ch.cat(accepted_samples), ch.tensor([num_accepted / num_sampled])

# Author: pstefanou12@
"""Drawing from a torch.Generator without touching torch's global RNG.

Models take a ``generator``; None draws from torch's default generator, so
a fit is then reproducible only under ``torch.manual_seed``. Functions such as
``torch.randn`` take the generator directly. ``torch.distributions`` draws
only from the default generator, so ``fork`` reseeds it from the generator
for the duration of a block and restores it afterwards.
"""

from collections.abc import Iterator, Sequence
import contextlib
from typing import Optional
import warnings

import torch as ch
import torch.distributions

from delphi.base import errors

# Exclusive bound of a drawn seed, which manual_seed takes as an int64.
_SEED_BOUND = 2**62


def draw_seed(generator: Optional[ch.Generator] = None) -> int:
    """Return a seed drawn from generator, or from the default generator."""
    device = None if generator is None else generator.device
    return int(ch.randint(_SEED_BOUND, (), generator=generator, device=device))


@contextlib.contextmanager
def seeded(seed: int) -> Iterator[None]:
    """Seed torch's default generators within the block, then restore them.

    Args:
        seed: The seed of the block's draws.
    """
    # Seeding an uninitialized CUDA would queue a seed that outlives the block.
    cuda = ch.cuda.is_initialized()
    devices = list(range(ch.cuda.device_count())) if cuda else []
    with ch.random.fork_rng(devices=devices):
        ch.random.default_generator.manual_seed(seed)
        if cuda:
            ch.cuda.manual_seed_all(seed)
        yield


@contextlib.contextmanager
def fork(generator: Optional[ch.Generator]) -> Iterator[None]:
    """Draw from the default generators seeded by generator within the block.

    Each block advances generator, so successive blocks draw differently.

    Args:
        generator: The source of the block's draws; None leaves the default
            generators as they are, and the block draws from them.
    """
    if generator is None:
        yield
        return
    with seeded(draw_seed(generator)):
        yield


def sample(
    distribution: torch.distributions.Distribution,
    sample_shape: Sequence[int] = (),
    generator: Optional[ch.Generator] = None,
) -> ch.Tensor:
    """Return ``distribution.sample(sample_shape)``, drawn from generator.

    For distributions delphi does not own, such as a caller's reference
    distribution or torch's ``MultivariateNormal``, whose ``sample`` takes no
    generator. Delphi's truncated distributions take one in their constructor.

    Args:
        distribution: The distribution to draw from.
        sample_shape: Leading shape of the draws.
        generator: The source of the draws; None draws from the default
            generator.
    """
    with fork(generator):
        return distribution.sample(ch.Size(sample_shape))


def from_rand_seed(
    rand_seed: Optional[int],
    generator: Optional[ch.Generator],
    stacklevel: int = 3,
) -> Optional[ch.Generator]:
    """Return generator, or a generator seeded by the deprecated rand_seed.

    Args:
        rand_seed: The deprecated seed, or None.
        generator: The generator passed alongside it.
        stacklevel: The deprecation warning's stack level.

    Raises:
        errors.InvalidArgumentValueError: If both are given.
    """
    if rand_seed is None:
        return generator
    warnings.warn(
        "rand_seed is deprecated and no longer seeds torch's global RNG; pass "
        "generator=torch.Generator().manual_seed(rand_seed) instead.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )
    if generator is not None:
        raise errors.InvalidArgumentValueError("pass rand_seed or generator, not both.")
    return ch.Generator().manual_seed(rand_seed)

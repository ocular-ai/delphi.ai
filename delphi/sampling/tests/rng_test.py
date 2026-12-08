# Author: pstefanou12@
"""Tests for delphi.sampling.rng."""

import torch as ch
import torch.distributions

from delphi.sampling import rng

_NORMAL = torch.distributions.Normal(0.0, 1.0)


def test_sample_repeats_under_the_same_seed_and_restores_the_global_rng():
    state = ch.random.get_rng_state()
    first = rng.sample(_NORMAL, (5,), ch.Generator().manual_seed(3))
    second = rng.sample(_NORMAL, (5,), ch.Generator().manual_seed(3))
    assert ch.equal(first, second)
    assert ch.equal(state, ch.random.get_rng_state())


def test_successive_samples_from_one_generator_differ():
    generator = ch.Generator().manual_seed(0)
    first = rng.sample(_NORMAL, (5,), generator)
    assert not ch.equal(first, rng.sample(_NORMAL, (5,), generator))


def test_without_a_generator_sample_draws_from_the_global_rng():
    ch.manual_seed(1)
    expected = _NORMAL.sample((5,))
    ch.manual_seed(1)
    assert ch.equal(rng.sample(_NORMAL, (5,)), expected)


def test_seeded_blocks_repeat():
    with rng.seeded(7):
        first = ch.randn(3)
    with rng.seeded(7):
        assert ch.equal(ch.randn(3), first)

# Author: pstefanou12@
"""Tests for delphi.sampling.empirical."""

import torch as ch

from delphi.sampling import empirical


def test_draws_come_from_the_pool():
    ch.manual_seed(0)
    pool = ch.arange(20.0).reshape(10, 2)
    samples = empirical.Empirical(pool).sample((50,))
    assert samples.shape == (50, 2)
    assert bool((samples[:, None, :] == pool).all(-1).any(-1).all())


def test_shapes():
    dist = empirical.Empirical(ch.zeros(10, 3))
    assert dist.event_shape == (3,)
    assert dist.batch_shape == ()
    assert dist.sample((4, 5)).shape == (4, 5, 3)
    assert dist.sample().shape == (3,)


def test_device_follows_pool():
    pool = ch.zeros(5, 2, device="meta")
    assert empirical.Empirical(pool).sample((3,)).device == pool.device

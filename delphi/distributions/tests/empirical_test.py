# Author: pstefanou12@
"""Tests for delphi.distributions.empirical."""

import torch as ch

from delphi.distributions import empirical


def test_draws_come_from_the_samples():
    ch.manual_seed(0)
    samples = ch.arange(20.0).reshape(10, 2)
    draws = empirical.Empirical(samples).sample((50,))
    assert draws.shape == (50, 2)
    assert bool((draws[:, None, :] == samples).all(-1).any(-1).all())


def test_shapes():
    dist = empirical.Empirical(ch.zeros(10, 3))
    assert dist.event_shape == (3,)
    assert dist.batch_shape == ()
    assert dist.sample((4, 5)).shape == (4, 5, 3)
    assert dist.sample().shape == (3,)


def test_device_follows_samples():
    samples = ch.zeros(5, 2, device="meta")
    assert empirical.Empirical(samples).sample((3,)).device == samples.device


def test_validate_args_constructs_and_samples():
    dist = empirical.Empirical(ch.zeros(10, 3), validate_args=True)
    assert dist.sample((4,)).shape == (4, 3)

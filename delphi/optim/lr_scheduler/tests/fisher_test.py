# Author: pstefanou12@
"""Tests for the Fisher learning-rate schedule."""

import io

import pytest
import torch as ch
from torch import nn, optim

from delphi.optim.lr_scheduler import fisher


def _optimizer():
    return optim.SGD([nn.Parameter(ch.zeros(1))], lr=1.0)


def _rate(schedule):
    return schedule.optimizer.param_groups[0]["lr"]


def _advance(schedule, steps):
    for _ in range(steps):
        schedule.optimizer.step()
        schedule.step()


def test_decays_as_one_over_l_plus_mu_t():
    schedule = fisher.FisherLR(_optimizer(), mu=2.0, smoothness=50.0)
    _advance(schedule, 7)
    assert _rate(schedule) == pytest.approx(1.0 / (50.0 + 2.0 * 7))


def test_refresh_takes_the_new_constants_and_keeps_t():
    schedule = fisher.FisherLR(
        _optimizer(),
        mu=2.0,
        smoothness=50.0,
        curvature=lambda: (0.5, 4.0),
        refresh_every=10,
    )
    _advance(schedule, 9)
    assert _rate(schedule) == pytest.approx(1.0 / (50.0 + 2.0 * 9))
    _advance(schedule, 1)
    assert (schedule.mu, schedule.smoothness) == (0.5, 4.0)
    assert _rate(schedule) == pytest.approx(1.0 / (4.0 + 0.5 * 10))


def test_failed_refresh_keeps_the_old_constants():
    def unavailable():
        raise ValueError("no mass on the truncation set")

    schedule = fisher.FisherLR(
        _optimizer(),
        mu=2.0,
        smoothness=50.0,
        curvature=unavailable,
        refresh_every=5,
    )
    _advance(schedule, 5)
    assert (schedule.mu, schedule.smoothness) == (2.0, 50.0)
    assert _rate(schedule) == pytest.approx(1.0 / (50.0 + 2.0 * 5))


def test_inconsistent_refresh_is_ignored():
    schedule = fisher.FisherLR(
        _optimizer(),
        mu=2.0,
        smoothness=50.0,
        curvature=lambda: (9.0, 3.0),
        refresh_every=5,
    )
    _advance(schedule, 5)
    assert (schedule.mu, schedule.smoothness) == (2.0, 50.0)


def test_negative_refresh_interval_is_rejected():
    with pytest.raises(ValueError, match="refresh_every"):
        fisher.FisherLR(_optimizer(), mu=1.0, smoothness=2.0, refresh_every=-1)


def test_state_round_trips_through_torch_save_and_keeps_the_live_curvature():
    """A refreshing schedule's state pickles; its local curvature is not saved."""

    def curvature():
        return (0.5, 4.0)

    schedule = fisher.FisherLR(
        _optimizer(), mu=2.0, smoothness=50.0, curvature=curvature, refresh_every=3
    )
    _advance(schedule, 4)
    buffer = io.BytesIO()
    ch.save(schedule.state_dict(), buffer)
    buffer.seek(0)
    restored = fisher.FisherLR(
        _optimizer(), mu=1.0, smoothness=10.0, curvature=curvature, refresh_every=3
    )
    restored.load_state_dict(ch.load(buffer, weights_only=False))
    assert restored.curvature is curvature
    assert (restored.mu, restored.smoothness, restored.last_epoch) == (
        schedule.mu,
        schedule.smoothness,
        schedule.last_epoch,
    )

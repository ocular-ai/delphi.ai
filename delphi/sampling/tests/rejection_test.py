# Author: pstefanou12@
"""Tests for delphi.sampling.rejection."""

import pytest
import torch as ch
import torch.distributions

from delphi.base import errors
from delphi.configs.sampling import rejection as rejection_configs
from delphi.sampling import rejection


def test_returns_at_least_the_samples_asked_for():
    ch.manual_seed(0)
    samples, mass = rejection.rejection_sample(
        torch.distributions.Normal(0.0, 1.0).sample, lambda z: z > 1.0, 500
    )
    assert samples.size(0) >= 500
    assert bool((samples > 1.0).all())
    # P(z > 1) under a standard normal.
    assert float(mass) == pytest.approx(0.1587, abs=0.02)


def test_gives_up_on_a_set_with_no_mass():
    # Rate 28 puts 1.8e-08 of a Poisson's mass on {3, 4}; this once ran for
    # 5.5e7 draws per accepted sample instead of failing.
    with pytest.raises(errors.SamplingBudgetExceeded, match="almost no mass"):
        rejection.rejection_sample(
            torch.distributions.Poisson(ch.tensor([28.0])).sample,
            lambda z: ((z >= 3) & (z <= 4)).flatten(),
            100,
        )


def test_min_acceptance_is_configurable():
    # P(z > 3) is about 1e-3 under a standard normal, below the 1e-2 asked.
    config = rejection_configs.RejectionSamplingConfig(min_acceptance=1e-2)
    with pytest.raises(errors.SamplingBudgetExceeded, match="below 0.01"):
        rejection.rejection_sample(
            torch.distributions.Normal(0.0, 1.0).sample, lambda z: z > 3.0, 500, config
        )

# Author: pstefanou12@
"""Tests for the step rule shared by the truncated exponential families."""

import pytest
import torch as ch
import torch.distributions
import torch.nn

from delphi.distributions.truncated import (
    truncated_exponential,
)


def test_the_domain_set_takes_its_bisections_from_the_config():
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > 0.0, hyperparameters={"boundary_bisections": 2}
    )
    model.theta = torch.nn.Parameter(ch.tensor([-1.0]))
    model.step_pre_hook(None, (), {})
    with ch.no_grad():
        model.theta.fill_(2.0)
    model.step_post_hook(None, (), {})
    # Two halvings keep half of 1/4 of the step from -1 toward 2.
    assert model.theta.item() == -0.625


def test_noise_floor_uses_the_current_dimension_and_draw_count():
    model = truncated_exponential.TruncatedExponential(lambda z: z[:, 0] > 0)
    model.theta = torch.nn.Parameter(ch.tensor([-1.0, -2.0]))
    model._draws = 100
    assert model._noise_floor == pytest.approx(0.04)
    model._draws = 200
    assert model._noise_floor == pytest.approx(0.02)

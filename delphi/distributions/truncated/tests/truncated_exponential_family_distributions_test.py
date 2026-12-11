# Author: pstefanou12@
"""Tests for the step rule shared by the truncated exponential families."""

import torch as ch
import torch.distributions
import torch.nn

from delphi.distributions.truncated import truncated_exponential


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


def test_the_sublevel_set_takes_its_bisections_from_the_config():
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > 0.0,
        hyperparameters={"projection_bisections": 7, "iterations": 1},
        generator=ch.Generator().manual_seed(0),
    )
    model.fit(torch.distributions.Exponential(1.0).sample([200, 1]))
    assert model.projection_set is not None
    assert model.projection_set.bisection_steps == 7

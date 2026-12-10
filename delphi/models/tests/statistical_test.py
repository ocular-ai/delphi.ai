# Author: pstefanou12@
"""Tests for delphi.models.statistical."""

import math

import pytest
import torch

from delphi.configs.models import statistical as statistical_configs
from delphi.models.statistical import StatisticalModel


class _Model(StatisticalModel[statistical_configs.StatisticalModelConfig]):
    """A statistical model that inherits hessian without supplying it."""

    defaults = statistical_configs.StatisticalModelConfig

    def __init__(self, hyperparameters: dict):
        super().__init__(hyperparameters=hyperparameters)
        self.theta = torch.nn.Parameter(torch.zeros(2))


def test_newton_refuses_an_inherited_hessian():
    with pytest.raises(ValueError, match="hessian"):
        _Model({"optimizer": "newton", "constant": True}).make_optimizer_and_schedule()


def test_polish_runs_only_with_newton_steps():
    assert _Model({}).polish_config() is None
    config = _Model({"newton_steps": 4, "newton_damped": True}).polish_config()
    assert config is not None
    assert (config.optimizer, config.iterations, config.lr) == ("newton", 4, 1.0)
    assert config.newton_damping_threshold == 0.0
    undamped = _Model({"newton_steps": 4}).polish_config()
    assert undamped is not None and undamped.newton_damping_threshold == math.inf


def test_pre_polish_hook_starts_from_the_average():
    model = _Model({"newton_steps": 1})
    run = type("Run", (), {"avg_params": torch.tensor([1.0, -2.0])})()
    model.pre_polish_hook(run)
    assert torch.equal(model.theta.data, torch.tensor([1.0, -2.0]))

# Author: pstefanou12@
"""Tests for delphi.models.statistical."""

import pytest
import torch
from torch import nn

from delphi.base import errors
from delphi.configs.models import statistical as statistical_configs
from delphi.models import statistical


class _Model(statistical.StatisticalModel[statistical_configs.StatisticalModelConfig]):
    """A statistical model that inherits hessian without supplying it."""

    defaults = statistical_configs.StatisticalModelConfig

    def __init__(self, hyperparameters: dict):
        super().__init__(hyperparameters=hyperparameters)
        self.theta = nn.Parameter(torch.zeros(2))


def test_newton_refuses_an_inherited_hessian():
    with pytest.raises(errors.InvalidArgumentValueError, match="hessian"):
        _Model({"optimizer": "newton", "constant": True}).make_optimizer_and_schedule()

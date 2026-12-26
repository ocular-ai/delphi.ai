# Author: pstefanou12@
"""A differentiable scalar problem for testing algorithms in isolation."""

from collections.abc import Callable
from typing import Any, ClassVar, Optional

import torch as ch
from torch import nn

from delphi import delphi, training
from delphi.configs.models import psgd
from delphi.projection_sets import projection_set
from delphi.utils import constants


class QuadraticConfig(psgd.PSGDModelConfig):
    """Accept every legacy algorithm name; projection is off by default."""

    supported_algorithms: ClassVar = tuple(constants.AlgorithmType)
    project: bool = False


class Quadratic(delphi.DelphiModel[QuadraticConfig]):
    """Minimize half the squared distance from the observation."""

    defaults = QuadraticConfig
    project_initial = False
    fixed_radius = False

    def __init__(self, **config: Any) -> None:
        super().__init__(hyperparameters={"iterations": 5, "scheduler": None, **config})
        self.weight = nn.Parameter(ch.tensor([2.0]))
        self.projection_set: Optional[projection_set.ProjectionSet] = None
        self.radius: Optional[float] = None

    def stage(self, **options: Any) -> training.Stage:
        return training.Stage(config=self.hp, **options)

    def forward(self, x: ch.Tensor) -> ch.Tensor:
        return self.weight.expand(x.size(0), 1)

    def loss(self, batch: Any, criterion: Optional[Callable] = None) -> ch.Tensor:
        return (self.weight - batch).square().sum() / 2

    def hessian(self, theta: ch.Tensor) -> ch.Tensor:
        return ch.ones(1, 1).to(theta)

    def decrement_tolerance(self) -> float:
        return 0.0

    def default_projection_set(self) -> projection_set.ProjectionSet:
        raise AssertionError("No default projection expected")

    def project_parameters(self, project: Callable[[ch.Tensor], ch.Tensor]) -> None:
        self.weight.copy_(project(self.weight))

    def batch_metrics(self) -> dict[str, float]:
        return {"weight": self.weight.item()}

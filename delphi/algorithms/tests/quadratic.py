# Author: pstefanou12@
"""A differentiable scalar problem for testing algorithms in isolation."""

from collections.abc import Callable
from typing import Any, ClassVar, Optional

import torch as ch

from delphi.configs.models import psgd
import delphi.delphi
from delphi.projection_sets.projection_set import ProjectionSet
import delphi.training
from delphi.utils import constants


class Settings(psgd.PSGDModelConfig):
    """Allow comparisons of all three procedures on identical data."""

    supported_algorithms: ClassVar = tuple(constants.AlgorithmType)
    project: bool = False


class Quadratic(delphi.delphi.DelphiModel[Settings]):
    """Minimize half the squared distance from the observation."""

    defaults = Settings
    project_initial = False
    fixed_radius = False

    def __init__(self, **settings: Any) -> None:
        super().__init__(
            hyperparameters={"iterations": 5, "scheduler": None, **settings}
        )
        self.weight = ch.nn.Parameter(ch.tensor([2.0]))
        self.projection_set: Optional[ProjectionSet] = None
        self.radius: Optional[float] = None

    def stage(self, **options: Any) -> delphi.training.Stage:
        return delphi.training.Stage(
            name="test", config=self.hyperparameters, **options
        )

    def forward(self, x: ch.Tensor) -> ch.Tensor:
        return self.weight.expand(x.size(0), 1)

    def loss(self, batch: Any, criterion: Optional[Callable] = None) -> ch.Tensor:
        return (self.weight - batch).square().sum() / 2

    def hessian(self, theta: ch.Tensor) -> ch.Tensor:
        return ch.ones(1, 1).to(theta)

    def decrement_tolerance(self) -> float:
        return 0.0

    def default_projection_set(self) -> ProjectionSet:
        raise AssertionError("No default projection expected")

    def project_parameters(self, project: Callable[[ch.Tensor], ch.Tensor]) -> None:
        self.weight.copy_(project(self.weight))

    def batch_metrics(self) -> dict[str, float]:
        return {"weight": self.weight.item()}

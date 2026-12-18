# Author: pstefanou12@
"""Configuration model for the models fit by projected SGD."""

from collections.abc import Callable
from typing import ClassVar, Literal, Optional, Union

import pydantic
import torch as ch

from delphi.configs.models.statistical import StatisticalModelConfig
from delphi.projection_sets.projection_set import ProjectionSet
from delphi.utils import constants


class PSGDModelConfig(StatisticalModelConfig):
    """Base config of the models fit by projected SGD over growing radii.

    Attributes:
        project: Enable the optional parameter projection.
        projection_set: Default set, a fixed set or a tensor transform.
        projection_schedule: Auto preserves the estimator's radius rule.
            Additive increases the budget by one per phase.
        rate: Factor the projection radius grows by per phase when alpha is
            unknown.
        max_radius: Largest radius those phases reach.
    """

    supported_algorithms: ClassVar[tuple[constants.AlgorithmType, ...]] = (
        constants.AlgorithmType.PROJECTED,
    )
    algorithm: constants.AlgorithmType = constants.AlgorithmType.PROJECTED
    project: bool = True
    projection_set: Union[
        Literal["default", "none"],
        pydantic.InstanceOf[ProjectionSet],
        Callable[[ch.Tensor], ch.Tensor],
    ] = "default"
    projection_schedule: Literal["auto", "fixed", "additive", "geometric"] = "auto"
    phase_loss_tol: Optional[float] = pydantic.Field(default=1e-3, ge=0.0)
    phase_relative_loss_tol: Optional[float] = pydantic.Field(default=None, ge=0.0)
    phase_loss_increase_tol: Optional[float] = pydantic.Field(default=None, ge=0.0)
    rate: float = pydantic.Field(default=1.5, gt=1.0)
    max_radius: float = pydantic.Field(default=50.0, gt=0.0)

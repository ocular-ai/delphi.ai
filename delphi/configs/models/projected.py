# Author: pstefanou12@
"""Configuration of the models whose fit may project its parameters.

A projected fit is one update rule, a projector (``project`` and
``projection_set``) and a phase policy (``phases``).
"""

from collections.abc import Callable, Mapping
from typing import Any, ClassVar, Literal, Union

import pydantic
import torch as ch

from delphi.configs.algorithms import phases as phases_configs
from delphi.configs.models import statistical
from delphi.projection_sets import projection_set

# The config has a field named after the module.
_ProjectionSet = projection_set.ProjectionSet


class ProjectedModelConfig(statistical.StatisticalModelConfig):
    """Base config of the models with a projection set.

    Attributes:
        project: Enable the optional parameter projection.
        projection_set: Default set, a fixed set or a tensor transform.
        phases: The phase policy, a name or a section. By default the set
            widens until it is known to hold the optimum.
    """

    # The estimator's own defaults of a widening section, under explicit ones.
    widening_defaults: ClassVar[Mapping[str, Any]] = {}

    project: bool = True
    projection_set: Union[
        Literal["default", "none"],
        pydantic.InstanceOf[_ProjectionSet],
        Callable[[ch.Tensor], ch.Tensor],
    ] = "default"
    phases: phases_configs.PhasesConfig = pydantic.Field(
        default_factory=lambda: phases_configs.WideningSublevelConfig(loss_tol=None),
        validate_default=True,
    )

    @pydantic.field_validator("phases", mode="before")
    @classmethod
    def name_phases(cls, value: Any) -> Any:
        """Accept a policy's name for its default section."""
        return {"name": value} if isinstance(value, str) else value

    @pydantic.field_validator("phases")
    @classmethod
    def layer_widening_defaults(
        cls, value: phases_configs.PhasesConfig
    ) -> phases_configs.PhasesConfig:
        """Fill a widening section's unset fields with the estimator's defaults.

        Only what the caller set counts as set, so converting the config to
        another estimator's takes that estimator's defaults.
        """
        layered = value.model_copy()
        given = value.model_fields_set | {"name"}
        if isinstance(value, phases_configs.WideningSublevelConfig):
            for field, default in cls.widening_defaults.items():
                if field not in given:
                    object.__setattr__(layered, field, default)
        object.__setattr__(layered, "__pydantic_fields_set__", given)
        return layered

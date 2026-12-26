# Author: pstefanou12@
"""Configuration of the phase policies, selected by ``name``::

{"phases": {"name": "single"}}
{"phases": {"name": "widening_sublevel", "schedule": "geometric"}}
"""

from typing import Annotated, Literal, Optional, Union

import pydantic

from delphi.utils import constants


class SinglePhaseConfig(pydantic.BaseModel):
    """Train once, on the problem as configured."""

    model_config = pydantic.ConfigDict(extra="forbid")

    name: Literal[constants.PhasePolicyType.SINGLE] = constants.PhasePolicyType.SINGLE


class WideningSublevelConfig(pydantic.BaseModel):
    """Retrain on a wider set each phase until the best loss settles.

    An estimator may replace these defaults (see
    ``ProjectedModelConfig.widening_defaults``). A tolerance of None is off.

    Attributes:
        schedule: Auto keeps the estimator's rule: one fixed set when its
            radius is known, else geometric. Additive adds one per phase.
        rate: Factor the radius grows by per geometric phase.
        max_radius: Largest radius the phases reach.
        loss_tol: Stop when a phase moves the best loss by at most this.
        relative_loss_tol: As loss_tol, relative to the previous best loss.
        increase_tol: Stop when a phase raises the best loss by more.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    name: Literal[constants.PhasePolicyType.WIDENING_SUBLEVEL] = (
        constants.PhasePolicyType.WIDENING_SUBLEVEL
    )
    schedule: constants.WideningSchedule = constants.WideningSchedule.AUTO
    rate: float = pydantic.Field(default=1.5, gt=1.0)
    max_radius: float = pydantic.Field(default=50.0, ge=0.0)
    loss_tol: Optional[float] = pydantic.Field(default=1e-3, ge=0.0)
    relative_loss_tol: Optional[float] = pydantic.Field(default=None, ge=0.0)
    increase_tol: Optional[float] = pydantic.Field(default=None, ge=0.0)


PhasesConfig = Annotated[
    Union[SinglePhaseConfig, WideningSublevelConfig],
    pydantic.Field(discriminator="name"),
]

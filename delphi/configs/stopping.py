# Author: pstefanou12@
"""Stopping-criterion sections of the config.

Each criterion is a section selected by ``name``, as in
``"stop": [{"name": "decrement"}, {"name": "gradient_norm", "tol": 1e-6}]``;
a bare name takes the criterion's defaults. A listed criterion always runs,
regardless of ``early_stopping``.
"""

from typing import Annotated, Any, Literal, Optional, Union

import pydantic


class GradientNormConfig(pydantic.BaseModel):
    """The mean of the last ``window`` gradient norms below ``tol``."""

    model_config = pydantic.ConfigDict(extra="forbid")

    name: Literal["gradient_norm"] = "gradient_norm"
    tol: float = pydantic.Field(default=1e-4, ge=0.0)
    window: int = pydantic.Field(default=5, ge=1)


class DecrementConfig(pydantic.BaseModel):
    """The squared Newton decrement at most ``tolerance``.

    None takes the optimizer section's ``tolerance``, then the model's.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    name: Literal["decrement"] = "decrement"
    tolerance: Optional[float] = pydantic.Field(
        default=None, ge=0.0, allow_inf_nan=False
    )


class LossChangeConfig(pydantic.BaseModel):
    """The training loss moving by less than ``tol`` between updates."""

    model_config = pydantic.ConfigDict(extra="forbid")

    name: Literal["loss_change"] = "loss_change"
    tol: float = pydantic.Field(default=1e-9, ge=0.0)


Stop = Annotated[
    Union[GradientNormConfig, DecrementConfig, LossChangeConfig],
    pydantic.Field(discriminator="name"),
]


def named(value: Any) -> Any:
    """Expand a bare criterion name into its section."""
    return {"name": value} if isinstance(value, str) else value

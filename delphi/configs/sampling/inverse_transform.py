# Author: pstefanou12@
"""Configuration for inverse transform sampling."""

import math
from typing import Union

import pydantic
import torch as ch

from delphi.base import errors


class InverseTransformSamplingConfig(pydantic.BaseModel):
    """Configuration for ``delphi.sampling.inverse_transform``.

    The set is the axis-aligned box ``[lower, upper]``. Each bound is a
    scalar or a tensor broadcasting against a sample's coordinates.

    Attributes:
        lower: Lower corner; ``-inf`` leaves the side open.
        upper: Upper corner; ``inf`` leaves the side open.
    """

    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)

    lower: Union[ch.Tensor, float] = -math.inf
    upper: Union[ch.Tensor, float] = math.inf

    @pydantic.model_validator(mode="after")
    def check_bounds(self) -> "InverseTransformSamplingConfig":
        """Validate that lower does not exceed upper."""
        if bool((ch.as_tensor(self.lower) > ch.as_tensor(self.upper)).any()):
            raise errors.InvalidArgumentValueError("lower must not exceed upper.")
        return self

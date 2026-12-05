# Author: pstefanou12@
"""Configuration for L1 regression under a hinge constraint."""

from typing import Literal, Optional

import pydantic

from delphi.configs import base
from delphi.configs.learning import l1_regression


class ConstrainedRegressionConfig(base.DelphiConfig):
    """Configuration for ``ConstrainedRegression``.

    Each iteration solves the Lagrangian at one multiplier, so
    ``iterations`` caps the solves of the multiplier search.

    Attributes:
        dtype: float64 only, as each solve is an ``L1Regression``.
        rho: The tolerance: the most the positives' mean shortfall
            ``max(1 - p, 0)`` may be.
        tolerance: Relative gap between the meeting value of the search's
            two lines and a solve's Lagrangian value at which the search
            stops; it bounds the returned fit's excess objective. 1e-3 took
            about 8 solves against 14 to the exact multiplier.
        rank_tolerance: Singular values of the design below this, relative
            to the largest, mark directions the sample cannot tell from zero.
        l1: The config of each Lagrangian solve's ``L1Regression``.
    """

    iterations: Optional[int] = pydantic.Field(default=50, ge=1)
    dtype: Literal["float32", "float64"] = "float64"
    rho: float = pydantic.Field(default=1e-4, gt=0.0, lt=1.0)
    tolerance: float = pydantic.Field(default=1e-3, gt=0.0)
    rank_tolerance: float = pydantic.Field(default=1e-10, gt=0.0)
    l1: l1_regression.L1RegressionConfig = l1_regression.L1RegressionConfig()

    @pydantic.field_validator("dtype")
    @classmethod
    def check_dtype(cls, dtype: str) -> str:
        """Reject float32, in which the L1 solves can return NaN."""
        if dtype != "float64":
            raise ValueError(
                "ConstrainedRegression needs dtype float64, as its "
                f"L1Regression solves do; got {dtype}."
            )
        return dtype

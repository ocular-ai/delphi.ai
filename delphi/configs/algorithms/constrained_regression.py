# Author: pstefanou12@
"""Configuration for L1 regression under a hinge constraint."""

from typing import Literal, Optional

import pydantic

from delphi.configs import base
from delphi.configs.algorithms import l1_regression


class ConstrainedRegressionConfig(base.DelphiConfig):
    """Configuration for ``ConstrainedRegression``.

    The outer search runs one Lagrangian solve per phase. ``max_solves``
    caps the phases, so it counts the first solve at ``1 / rho``, and
    ``multiplier_tolerance`` is its stopping gap. Both are separate from the
    inner solve's ``l1.iterations`` and its tolerance. ``iterations``, the
    outer run's budget, is one solve and is not a field to set.

    Attributes:
        l1: Configures each Lagrangian solve's ``L1Regression``: its
            iteration cap and the duality gap and residuals it stops at.
        rho: The tolerance: the most the positives' mean shortfall
            ``max(1 - p, 0)`` may be.
        max_solves: Most Lagrangian solves the multiplier search makes.
        multiplier_tolerance: Relative gap between the meeting value of the
            search's two lines and a solve's Lagrangian value at which the
            search stops; it bounds the returned fit's excess objective.
            1e-4 took about 8 solves against 15 to the exact multiplier;
            1e-3 took 6, but left a truncated beta prime's fit 0.17 off.
        rank_tolerance: Singular values of the design below this, relative
            to the largest, mark directions the sample cannot tell from zero.
    """

    iterations: Optional[int] = pydantic.Field(default=1, ge=1)
    dtype: Literal["float32", "float64"] = "float64"
    l1: l1_regression.L1RegressionConfig = l1_regression.L1RegressionConfig()
    rho: float = pydantic.Field(default=1e-4, gt=0.0, lt=1.0)
    max_solves: int = pydantic.Field(default=50, ge=1)
    multiplier_tolerance: float = pydantic.Field(default=1e-4, gt=0.0)
    rank_tolerance: float = pydantic.Field(default=1e-10, gt=0.0)

    @pydantic.field_validator("dtype")
    @classmethod
    def check_dtype(cls, dtype: str) -> str:
        """Reject float32, as ``L1RegressionConfig`` does."""
        if dtype != "float64":
            raise ValueError(
                "ConstrainedRegression needs dtype float64: in float32 its "
                f"interior point can return NaN; got {dtype}."
            )
        return dtype

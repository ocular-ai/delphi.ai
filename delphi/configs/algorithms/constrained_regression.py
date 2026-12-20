# Author: pstefanou12@
"""Configuration for L1 regression under a hinge constraint."""

from typing import Any, Literal, Optional
import warnings

import pydantic

from delphi.configs import base
from delphi.configs.algorithms import l1_regression

# Fields the config took from ``L1RegressionConfig`` before composing it.
_LEGACY_L1_FIELDS = ("iterations", "tolerance")


class ConstrainedRegressionConfig(base.DelphiConfig):
    """Configuration for ``ConstrainedRegression``.

    The outer search runs one Lagrangian solve per phase. ``max_solves``
    caps the phases, so it counts the first solve at ``1 / rho``, and
    ``multiplier_tolerance`` is its stopping gap. Both are separate from the
    inner solve's ``l1.iterations`` and its tolerance. ``iterations``, the
    outer run's budget, is one solve and is not a field to set.

    The L1 fields ``iterations`` and ``tolerance`` still work as flat
    spellings of ``l1.iterations`` and ``l1.tolerance``, with a
    ``DeprecationWarning``.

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

    @pydantic.model_validator(mode="before")
    @classmethod
    def translate_flat_l1_fields(cls, data: Any) -> Any:
        """Move the flat ``iterations`` and ``tolerance`` into ``l1``."""
        if not isinstance(data, dict):
            return data
        legacy = [name for name in _LEGACY_L1_FIELDS if name in data]
        if not legacy:
            return data
        section = data.get("l1", {})
        if not isinstance(section, dict):
            raise ValueError(
                f"set {', '.join(legacy)} inside l1, not beside an l1 config."
            )
        warnings.warn(
            f"{', '.join(legacy)} configure the inner L1 solve; set them in "
            "l1 instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        moved = {name: data[name] for name in legacy}
        rest = {k: v for k, v in data.items() if k not in legacy}
        return {**rest, "l1": {**moved, **section}}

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

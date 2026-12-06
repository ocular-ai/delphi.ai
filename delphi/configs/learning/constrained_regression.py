# Author: pstefanou12@
"""Configuration for L1 regression under a hinge constraint."""

import pydantic

from delphi.configs.learning import l1_regression


class ConstrainedRegressionConfig(l1_regression.L1RegressionConfig):
    """Configuration for ``ConstrainedRegression``.

    The inherited fields configure each Lagrangian solve's ``L1Regression``:
    ``iterations`` caps its Newton steps and ``tolerance`` is its duality gap.

    Attributes:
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

    rho: float = pydantic.Field(default=1e-4, gt=0.0, lt=1.0)
    max_solves: int = pydantic.Field(default=50, ge=1)
    multiplier_tolerance: float = pydantic.Field(default=1e-4, gt=0.0)
    rank_tolerance: float = pydantic.Field(default=1e-10, gt=0.0)

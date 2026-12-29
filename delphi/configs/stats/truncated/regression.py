# Author: pstefanou12@
"""Configuration models for the truncated regression estimators."""

from collections.abc import Mapping
from typing import Any, ClassVar, Optional

import pydantic

from delphi.configs.stats.truncated import linear


class TruncatedRegressionConfig(linear.TruncatedLinearModelConfig):
    """Configuration for truncated linear regression with known variance.

    ``optimizer`` takes any optimizer of ``delphi.configs.optimizers``. The
    default is Newton, on the full sample. The other defaults suit projected
    SGD, ``optimizer="sgd"``: one shuffled pass, one small batch per step,
    steps of 1 / (lambda i) from the Fisher schedule, and every iterate
    averaged. Newton steps on the full sample then take that average to the
    empirical MLE.

    Attributes:
        weight_bound: The B of the projection set, on the weight in the
            normalized coordinates the descent runs in; None drops the ball.
        newton_steps: Newton steps after an SGD descent, as
            ``delphi.configs.models.statistical.NewtonRefinementConfig``; on by
            default here.
        information_samples: Kept draws per sample for the conditional
            moments behind ``covariance``'s information matrix, where phi has
            no closed form; a sample's moments from m draws shrink its
            variances by about 1 / m.
    """

    default_optimizer: ClassVar[str] = "newton"

    batch_size: int = 10
    epochs: Optional[int] = pydantic.Field(default=1, ge=1)
    val: float = pydantic.Field(default=0.0, ge=0.0, le=1.0)
    optimizer_defaults: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "sgd": {"scheduler": {"name": "fisher", "refresh_every": 0}}
    }
    avg_burn_in: float = pydantic.Field(default=0.0, ge=0.0, lt=1.0)
    weight_bound: Optional[float] = pydantic.Field(default=None, gt=0.0)
    newton_steps: int = pydantic.Field(default=30, ge=0)
    information_samples: int = pydantic.Field(default=1000, ge=2)


class TruncatedUnknownVarianceRegressionConfig(TruncatedRegressionConfig):
    """Configuration for truncated linear regression with the variance learned.

    Newton is the default here too. The defaults for ``optimizer="sgd"``
    run a fixed number of gradient steps rather than passes over the data.
    That descent converges on its own: its tail average lands far closer to
    the MLE's likelihood than the true parameters do, so the sampled Newton
    steps would only add noise.

    Attributes:
        batch_size: Larger than the known variance's: the precision's
            gradient ``(y^2 - E[z^2 | S]) / 2`` is noisy enough at 10 to
            jitter it by about 2%.
        iterations: Gradient steps of the descent.
        avg_burn_in: Half, since the descent starts at OLS, far from the
            optimum along the precision, and an average over every iterate
            keeps that transient.
        newton_steps: Off; see above.
        newton_damped: On, for newton_steps set, since a full Newton step
            can overshoot lambda to where phi keeps almost no mass.
        variance_lr_scale: The precision's learning rate as a multiple of
            the weight's, at every step of the descent's schedule.
    """

    batch_size: int = 50
    epochs: Optional[int] = pydantic.Field(default=None, ge=1)
    iterations: Optional[int] = pydantic.Field(default=5000, ge=1)
    avg_burn_in: float = pydantic.Field(default=0.5, ge=0.0, lt=1.0)
    newton_steps: int = pydantic.Field(default=0, ge=0)
    newton_damped: bool = True
    variance_lr_scale: float = pydantic.Field(default=1.0, gt=0.0)


class TruncatedLinearDynamicalSystemConfig(TruncatedRegressionConfig):
    """Configuration for a truncated linear dynamical system.

    By default, SGD: one pass over the pairs in temporal order, one pair per
    step, at a constant step. The estimator's guarantee covers that pass,
    where no iterate has seen a later pair. Other first-order optimizers run
    without it, and Newton is not supported.

    Attributes:
        c_s: Sets ``s = c_s (sqrt(log(1 / alpha)) + 1)``; the warm-up's
            covariance divided by s bounds the confidence ellipsoid.
        c_eta: The step is ``(2 / alpha) ** c_eta``.
        c_gamma: A step is censor-aware when its sampled survival mass
            reaches ``2 gamma``, for ``gamma = (alpha / 2) ** c_gamma``.
        warm_start_fraction: Share of the leading pairs fit by least squares.
    """

    default_optimizer: ClassVar[str] = "sgd"

    c_s: float = pydantic.Field(default=10.0, gt=0.0)
    c_eta: float = pydantic.Field(default=0.5, ge=0.0)
    c_gamma: float = pydantic.Field(default=2.0, gt=0.0)
    warm_start_fraction: float = pydantic.Field(default=0.25, gt=0.0, lt=1.0)

    batch_size: int = 1
    epochs: Optional[int] = pydantic.Field(default=1, ge=1)
    val: float = pydantic.Field(default=0.0, ge=0.0, le=1.0)
    shuffle: bool = False
    optimizer_defaults: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "sgd": {"scheduler": None}
    }
    avg_burn_in: float = pydantic.Field(default=0.5, ge=0.0, lt=1.0)
    newton_steps: int = pydantic.Field(default=0, ge=0)


class TruncatedLassoRegressionConfig(linear.TruncatedLinearModelConfig):
    """Configuration for truncated lasso regression.

    One sample per step at a constant step size, as their Algorithm 1, on
    the unscaled design matrix. The iterates after the first half are
    averaged, since the descent starts at the smallest-L1 point of E_r,
    which is often zero.
    """

    batch_size: int = 1
    iterations: Optional[int] = pydantic.Field(default=20000, ge=1)
    val: float = pydantic.Field(default=0.0, ge=0.0, le=1.0)
    optimizer_defaults: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "*": {"scheduler": None}
    }
    scale_covariates: bool = False

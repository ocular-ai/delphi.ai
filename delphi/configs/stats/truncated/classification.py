# Author: pstefanou12@
"""Configuration models for the truncated classification estimators."""

from collections.abc import Mapping
from typing import Any, ClassVar, Optional

import pydantic

from delphi.configs.stats.truncated.linear import TruncatedLinearModelConfig


class TruncatedClassificationConfig(TruncatedLinearModelConfig):
    """Configuration shared by the truncated classifiers.

    The descent is projected SGD with steps of 1 / (lambda i) from the
    Fisher schedule and every iterate averaged; Fisher scoring steps on the
    full sample then take that average to the empirical MLE.

    Attributes:
        num_samples: Draws per sample and label estimating the loss.
        radius: ``log(1 / alpha')`` for the smallest per-label mass alpha'
            R_alpha' admits; None takes alpha' = alpha^2, or starts from
            the descent's start when alpha is unknown.
        newton_steps: Fisher scoring steps after the descent, as
            ``delphi.configs.models.statistical.NewtonRefinementConfig``.
    """

    batch_size: int = 10
    epochs: Optional[int] = pydantic.Field(default=1, ge=1)
    val: float = pydantic.Field(default=0.0, ge=0.0, le=1.0)
    optimizer_defaults: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "sgd": {"scheduler": {"name": "fisher"}}
    }
    avg_burn_in: float = pydantic.Field(default=0.0, ge=0.0, lt=1.0)
    num_samples: int = pydantic.Field(default=200, ge=1)
    radius: Optional[float] = pydantic.Field(default=None, gt=0.0)
    newton_steps: int = pydantic.Field(default=10, ge=0)


class TruncatedBinaryRegressionConfig(TruncatedClassificationConfig):
    """Configuration for truncated probit and logistic regression.

    Attributes:
        latent_grid_size: Evenly spaced values of the latent mean ``w^T x``
            at which the label masses are evaluated. R_alpha holds the
            weights whose every latent mean lies where both masses reach
            alpha, an interval whose ends this grid locates.
    """

    latent_grid_size: int = pydantic.Field(default=2001, ge=2)


class TruncatedMultinomialLogisticRegressionConfig(TruncatedClassificationConfig):
    """Configuration for truncated multinomial logistic regression.

    Attributes:
        batch_size: Samples per step. The Fisher schedule's first step is
            1 / smoothness, so its noise grows with the parameter count over
            the batch; ten samples throw a margin set's iterate far from the
            truth, where the sampler's gradient is too weak to return.
        iterations: Gradient steps of the descent. The Newton steps take
            its average to the MLE, and more steps leave the fit no
            closer to it; the gap left is the sampler's noise.
        newton_steps: Fisher scoring steps after the descent; the average
            is close enough by then that more only add sampler noise.
    """

    batch_size: int = 100
    epochs: Optional[int] = pydantic.Field(default=None, ge=1)
    iterations: Optional[int] = pydantic.Field(default=300, ge=1)
    newton_steps: int = pydantic.Field(default=3, ge=0)

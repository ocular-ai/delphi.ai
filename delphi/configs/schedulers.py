# Author: pstefanou12@
"""Learning-rate scheduler options.

One section per scheduler, selected by its ``name``. A section's fields are
torch's own parameter names, so ``kwargs()`` is what the scheduler's
constructor takes; the fields in ``model_only`` are read by delphi instead.
``LEGACY_PREFIXES`` maps the flat spellings that predate sections
(``step_lr_gamma``) onto them.
"""

from typing import Annotated, ClassVar, Literal, Optional, Union

import pydantic


class SchedulerOptions(pydantic.BaseModel):
    """Fields shared by every scheduler section.

    Attributes:
        name: The scheduler, a ``constants.SchedulerType`` value.
        warmup_steps: Steps of linear warmup before the scheduler, which
            delphi implements by wrapping it in a SequentialLR; 0 disables
            it. A plateau scheduler takes no warmup.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    model_only: ClassVar[frozenset[str]] = frozenset({"name", "warmup_steps"})
    name: str
    warmup_steps: int = pydantic.Field(default=0, ge=0)

    def kwargs(self) -> dict:
        """Return the keyword arguments of the torch scheduler."""
        return self.model_dump(exclude=set(self.model_only), exclude_none=True)


class StepLROptions(SchedulerOptions):
    """Options of torch.optim.lr_scheduler.StepLR.

    Attributes:
        step_size: Epochs between learning-rate decays.
        gamma: Multiplicative decay factor.
    """

    name: Literal["step"] = "step"
    step_size: int = pydantic.Field(default=100, ge=1)
    gamma: float = pydantic.Field(default=0.1, ge=0.0, le=1.0)


class MultiStepLROptions(SchedulerOptions):
    """Options of torch.optim.lr_scheduler.MultiStepLR.

    Attributes:
        milestones: Epoch indices at which to decay.
        gamma: Multiplicative decay factor.
    """

    name: Literal["multi_step"] = "multi_step"
    milestones: list[int] = pydantic.Field(default_factory=lambda: [30, 60, 90])
    gamma: float = pydantic.Field(default=0.1, ge=0.0, le=1.0)


class ExponentialLROptions(SchedulerOptions):
    """Options of torch.optim.lr_scheduler.ExponentialLR.

    Attributes:
        gamma: Multiplicative decay factor applied every epoch.
    """

    name: Literal["exponential"] = "exponential"
    gamma: float = pydantic.Field(default=0.95, ge=0.0, le=1.0)


class CosineLROptions(SchedulerOptions):
    """Options of torch.optim.lr_scheduler.CosineAnnealingLR.

    ``T_max`` comes from the trainer's budget, so it is not a field.

    Attributes:
        eta_min: Minimum learning rate.
    """

    name: Literal["cosine"] = "cosine"
    eta_min: float = pydantic.Field(default=0.0, ge=0.0)


class LinearLROptions(SchedulerOptions):
    """Options of torch.optim.lr_scheduler.LinearLR.

    ``total_iters`` comes from the trainer's budget, so it is not a field.

    Attributes:
        start_factor: Starting multiplier for the learning rate.
        end_factor: Final multiplier for the learning rate.
    """

    name: Literal["linear"] = "linear"
    start_factor: float = pydantic.Field(default=1.0, ge=0.0)
    end_factor: float = pydantic.Field(default=0.0, ge=0.0)


class CyclicLROptions(SchedulerOptions):
    """Options of torch.optim.lr_scheduler.CyclicLR.

    Attributes:
        base_lr: Lower learning-rate bound.
        max_lr: Upper learning-rate bound; None takes the optimizer's
            learning rate, known only once it exists.
        step_size_up: Steps in the ascending half-cycle.
        step_size_down: Steps in the descending half-cycle; None mirrors the
            ascending half.
        mode: Cycle shape.
        gamma: Decay factor for the ``exp_range`` mode.
    """

    name: Literal["cyclic"] = "cyclic"
    base_lr: float = pydantic.Field(default=0.0, ge=0.0)
    max_lr: Optional[float] = pydantic.Field(default=None, gt=0.0)
    step_size_up: int = pydantic.Field(default=2000, ge=1)
    step_size_down: Optional[int] = pydantic.Field(default=None, ge=1)
    mode: Literal["triangular", "triangular2", "exp_range"] = "triangular2"
    gamma: float = pydantic.Field(default=1.0, ge=0.0)


class PlateauLROptions(SchedulerOptions):
    """Options of torch.optim.lr_scheduler.ReduceLROnPlateau.

    Attributes:
        mode: Whether the tracked metric is minimized or maximized.
        factor: Multiplicative decay factor.
        patience: Epochs without improvement before decaying.
        threshold: Minimum change counted as an improvement.
        threshold_mode: Whether the threshold is relative or absolute.
        cooldown: Epochs to wait after a decay before resuming.
        min_lr: Learning-rate floor.
        eps: Minimum decay; smaller updates are ignored.
    """

    name: Literal["reduce_on_plateau"] = "reduce_on_plateau"
    mode: Literal["min", "max"] = "min"
    factor: float = pydantic.Field(default=0.1, ge=0.0, le=1.0)
    patience: int = pydantic.Field(default=10, ge=1)
    threshold: float = pydantic.Field(default=1e-4, ge=0.0)
    threshold_mode: Literal["rel", "abs"] = "rel"
    cooldown: int = pydantic.Field(default=0, ge=0)
    min_lr: float = pydantic.Field(default=0.0, ge=0.0)
    eps: float = pydantic.Field(default=1e-8, ge=0.0)


class InverseTimeLROptions(SchedulerOptions):
    """Options of delphi.optim.lr_scheduler.inverse_time.InverseTimeLR.

    Attributes:
        tau: Steps over which the rate falls by half.
    """

    name: Literal["inverse_time"] = "inverse_time"
    tau: float = pydantic.Field(default=100.0, gt=0.0)


class FisherLROptions(SchedulerOptions):
    """Options of delphi.optim.lr_scheduler.fisher.FisherLR.

    Both constants are read off the model's Hessian when omitted; setting
    either overrides that derivation.

    Attributes:
        mu: Strong-convexity constant, the smallest Hessian eigenvalue.
        smoothness: Smoothness constant, the largest eigenvalue.
        refresh_every: Steps between re-measuring both at the current
            iterate; 0 keeps the initial ones. Ignored when either is set.
    """

    name: Literal["fisher"] = "fisher"
    mu: Optional[float] = pydantic.Field(default=None, gt=0.0)
    smoothness: Optional[float] = pydantic.Field(default=None, gt=0.0)
    refresh_every: int = pydantic.Field(default=100, ge=0)


Scheduler = Annotated[
    Union[
        StepLROptions,
        MultiStepLROptions,
        ExponentialLROptions,
        CosineLROptions,
        LinearLROptions,
        CyclicLROptions,
        PlateauLROptions,
        InverseTimeLROptions,
        FisherLROptions,
    ],
    pydantic.Field(discriminator="name"),
]

SCHEMAS: dict[str, type[SchedulerOptions]] = {
    "step": StepLROptions,
    "multi_step": MultiStepLROptions,
    "exponential": ExponentialLROptions,
    "cosine": CosineLROptions,
    "linear": LinearLROptions,
    "cyclic": CyclicLROptions,
    "reduce_on_plateau": PlateauLROptions,
    "inverse_time": InverseTimeLROptions,
    "fisher": FisherLROptions,
}

# The prefix each scheduler's flat fields carried before sections, as in
# ``step_lr_gamma``.
LEGACY_PREFIXES: dict[str, str] = {
    "step": "step_lr_",
    "multi_step": "multi_step_",
    "exponential": "exponential_",
    "cosine": "cosine_",
    "linear": "linear_",
    "cyclic": "cyclic_",
    "reduce_on_plateau": "plateau_",
    "inverse_time": "inverse_time_",
    "fisher": "fisher_",
}

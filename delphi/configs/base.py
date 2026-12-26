# Author: pstefanou12@
"""Base Pydantic configuration models shared across delphi.

``DelphiConfig`` combines the trainer, optimizer/scheduler and dataset
concerns, and is what every config the delphi model and trainer consume
derives from.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Literal, Optional, TypeVar, Union
import warnings

import pydantic

from delphi.base import errors
from delphi.configs import dataset, optimizers, stopping
from delphi.utils import constants


class WarmStartConfig(pydantic.BaseModel):
    """Configuration of the warm start, a training stage before the main run.

    Setting ``warm_start_iterations`` or ``warm_start_epochs`` enables it.
    Each field overrides the main run's field of the same unprefixed name for
    the stage; one left as None inherits the main run's value.

    Attributes:
        warm_start_iterations: Stage budget in iterations.
        warm_start_epochs: Stage budget in epochs.
        warm_start_tol: Stage convergence tolerance.
        warm_start_early_stopping: Stage early stopping.
        warm_start_patience: Stage early-stopping patience in epochs.
        warm_start_grad_tol: Stage gradient norm threshold for stopping.
        warm_start_loss_tol: Stage epoch-level loss improvement tolerance.
    """

    warm_start_iterations: Optional[int] = pydantic.Field(
        default=None, ge=1, serialization_alias="iterations"
    )
    warm_start_epochs: Optional[int] = pydantic.Field(
        default=None, ge=1, serialization_alias="epochs"
    )
    warm_start_tol: Optional[float] = pydantic.Field(
        default=None, ge=0.0, serialization_alias="tol"
    )
    warm_start_early_stopping: Optional[bool] = pydantic.Field(
        default=None, serialization_alias="early_stopping"
    )
    warm_start_patience: Optional[int] = pydantic.Field(
        default=None, ge=1, serialization_alias="patience"
    )
    warm_start_grad_tol: Optional[float] = pydantic.Field(
        default=None, ge=0.0, serialization_alias="grad_tol"
    )
    warm_start_loss_tol: Optional[float] = pydantic.Field(
        default=None, serialization_alias="loss_tol"
    )

    @pydantic.model_validator(mode="after")
    def check_one_warm_start_budget(self):
        """Reject a warm start given both an iteration and an epoch budget."""
        if (
            self.warm_start_iterations is not None
            and self.warm_start_epochs is not None
        ):
            raise ValueError(
                "set at most one of warm_start_iterations and warm_start_epochs."
            )
        return self


class TrainerConfig(WarmStartConfig):
    """Configuration for the Trainer.

    Attributes:
        epochs: Maximum training epochs; mutually exclusive with iterations.
        iterations: Maximum training iterations; mutually exclusive with epochs.
        trials: Number of independent training runs.
        ema_decay: Exponential moving-average decay factor.
        avg_burn_in: Fraction of recorded iterates discarded before
            averaging, so the average covers only the tail of the run.
        tol: Convergence tolerance.
        early_stopping: Run the default early-stopping criteria: the
            optimizer's gradient-norm or loss-change test, ``loss_tol`` and
            ``patience``. Convergence tests such as Newton's always run.
            Warns when none of these is set, since nothing would stop.
        disable_no_grad: Disable torch.no_grad during validation.
        val_interval: Step frequency for mid-epoch validation; None disables it.
        patience: Early-stopping patience in epochs without improvement.
        grad_tol: Threshold of the default ``GradientNorm`` criterion; 0
            leaves it out.
        grad_tol_window: Window of the default ``GradientNorm`` criterion.
        loss_tol: Epoch-level loss improvement tolerance for early stopping.
        stop: Explicit stopping criteria, replacing the optimizer's defaults.
            They run regardless of ``early_stopping``; the first met stops.
        log_every: Logging frequency in steps.
        max_grad_norm: Maximum gradient norm for clipping; None disables it.
        tqdm: Enable tqdm progress bars.
        device: Compute device string (e.g. 'cpu', 'cuda').
        dtype: Floating dtype of a model that sets its own precision, such
            as the solvers whose duality gap needs float64.
        use_amp: Enable automatic mixed precision training.
        accumulate_grad_batches: Number of gradient accumulation steps.
        record_params_every: Step frequency for parameter vector snapshots;
            0 disables recording.
        checkpoint_dir: Directory for on-disk best-model checkpoints.
        checkpoint_every: Epoch frequency for periodic checkpoints; 0 disables.
        max_phases: Cap on training phases; None leaves the model's
            ``post_phase_hook`` to end them.
        callbacks: Built-in callbacks, each a name or a mapping with a
            ``name`` and options, e.g. ``["progress", {"name": "store",
            "path": "runs/a"}]``. They run before any passed to ``fit``.
        record_times: Record the wall time of each committed update.
        validation_pass: Which validation passes advance patience and the
            plateau scheduler: ``"epoch"`` for end-of-epoch passes or
            ``"interval"`` for those every ``val_interval`` steps.
    """

    model_config = pydantic.ConfigDict(extra="ignore")

    epochs: Optional[int] = pydantic.Field(default=None, ge=1)
    iterations: Optional[int] = pydantic.Field(default=None, ge=1)
    trials: int = pydantic.Field(default=1, ge=1)
    ema_decay: float = pydantic.Field(default=0.99, ge=0.0, lt=1.0)
    avg_burn_in: float = pydantic.Field(default=0.5, ge=0.0, lt=1.0)
    tol: float = pydantic.Field(default=1e-3, ge=0.0)
    early_stopping: bool = False
    disable_no_grad: bool = False
    val_interval: Optional[int] = pydantic.Field(default=None, ge=1)
    patience: Optional[int] = pydantic.Field(default=None, ge=1)
    grad_tol: float = pydantic.Field(default=0.0, ge=0.0)
    grad_tol_window: int = pydantic.Field(default=1, ge=1)
    loss_tol: Optional[float] = None
    stop: Optional[list[stopping.Stop]] = None
    log_every: int = pydantic.Field(default=50, ge=1)
    max_grad_norm: Optional[float] = None
    tqdm: bool = False
    device: str = "cpu"
    dtype: Literal["float32", "float64"] = "float32"
    use_amp: bool = False
    accumulate_grad_batches: int = pydantic.Field(default=1, ge=1)
    record_params_every: int = pydantic.Field(default=0, ge=0)
    checkpoint_dir: Optional[str] = None
    checkpoint_every: int = pydantic.Field(default=0, ge=0)
    max_phases: Optional[int] = pydantic.Field(default=None, ge=1)
    callbacks: list[Union[str, dict[str, Any]]] = pydantic.Field(default_factory=list)
    record_times: bool = False
    validation_pass: Literal["epoch", "interval"] = "epoch"

    @pydantic.field_validator("stop", mode="before")
    @classmethod
    def expand_criterion_names(cls, value: Any) -> Any:
        """Let a bare criterion name stand for its default section."""
        if isinstance(value, (list, tuple)):
            return [stopping.named(item) for item in value]
        return value

    @pydantic.field_validator("callbacks")
    @classmethod
    def check_callback_names(
        cls, value: list[Union[str, dict[str, Any]]]
    ) -> list[Union[str, dict[str, Any]]]:
        """Reject a callback name that is not a built-in."""
        # Imported here because delphi.callbacks reaches the trainer's types.
        from delphi import callbacks  # pylint: disable=import-outside-toplevel

        callbacks.check_named(value)
        return value

    @pydantic.model_validator(mode="after")
    def check_interval_passes_exist(self) -> TrainerConfig:
        """Reject interval validation passes without an interval."""
        if self.validation_pass == "interval" and self.val_interval is None:
            raise ValueError("validation_pass='interval' needs val_interval.")
        return self

    def warm_start_overlay(self) -> TrainerConfig:
        """Return this config with the warm-start section applied.

        Returns:
            A copy whose stage-overridable fields take the section's values.
        """
        update = self.model_dump(
            by_alias=True, include=set(WarmStartConfig.model_fields), exclude_none=True
        )
        # The trainer stops on exactly one budget, so the stage's replaces both.
        if self.warm_start_iterations is not None:
            update["epochs"] = None
        if self.warm_start_epochs is not None:
            update["iterations"] = None
        return self.model_copy(update=update)


class DelphiConfig(TrainerConfig, optimizers.OptimizerConfig, dataset.DatasetConfig):
    """Base for every config the delphi model and trainer consume.

    Combining the three concerns here is what lets ``DelphiModel`` read optimizer,
    scheduler and dataset fields as typed attributes. While ConfigT was bound
    to TrainerConfig alone, those fields were untypeable from the base class
    and every read had to go through ``getattr(..., default)``.
    """

    algorithm: Optional[constants.AlgorithmType] = None

    @pydantic.model_validator(mode="after")
    def validate_training(self) -> DelphiConfig:
        """Resolve the optimizer sections and reject incompatible choices.

        Raises:
            ValueError: For an unsupported algorithm, Newton or LBFGS with AMP
                or accumulation, Newton with gradient clipping, or both an
                iteration and an epoch budget.
        """
        self.resolve_optimizers()
        if self.algorithm is not None:
            if self.algorithm not in self.supported_algorithms:
                raise ValueError(
                    f"{self.algorithm} is unsupported for {type(self).__name__}."
                )
            warnings.warn(
                "algorithm is deprecated; use project and phases.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.resolve_legacy()
        closure_methods = (
            constants.OptimizerType.NEWTON,
            constants.OptimizerType.LBFGS,
        )
        if any(
            section.name in closure_methods
            for section in self.optimizer_sections.values()
        ) and (self.use_amp or self.accumulate_grad_batches != 1):
            raise ValueError(
                "Newton and LBFGS need closures. Disable AMP and set "
                "accumulate_grad_batches=1."
            )
        if self.max_grad_norm is not None and self._newton_options() is not None:
            raise ValueError(
                "Newton measures convergence by its gradient, which "
                "max_grad_norm would clip; damping already limits its steps."
            )
        if (
            {"epochs", "iterations"} <= self.model_fields_set
            and self.epochs is not None
            and self.iterations is not None
        ):
            raise ValueError("set one budget, epochs or iterations, not both.")
        return self

    supported_algorithms: ClassVar[tuple[constants.AlgorithmType, ...]] = (
        constants.AlgorithmType.GRADIENT,
    )

    def resolve_legacy(self) -> None:
        """Translate deprecated fields to their replacements; none by default."""

    def training_config(self: ConfigT) -> ConfigT:
        """Fill only omitted training fields, preserving explicit choices and their provenance.

        Returns:
            The resolved configuration for this procedure. A Newton solve uses
            full batches and a unit step unless explicitly configured otherwise.
        """
        defaults: dict[str, Any] = {}
        if "iterations" in self.model_fields_set and self.iterations is not None:
            defaults["epochs"] = None
        if "epochs" in self.model_fields_set and self.epochs is not None:
            defaults["iterations"] = None
        newton = self._newton_options()
        if newton is not None:
            defaults.update(self._newton_defaults(newton))
        resolved = self.model_copy()
        for name in (
            defaults.keys() & type(self).model_fields.keys()
        ) - self.model_fields_set:
            object.__setattr__(resolved, name, defaults[name])
        return resolved

    def _newton_options(self) -> Optional[optimizers.NewtonOptions]:
        """Return the first Newton section, or None if no optimizer is Newton."""
        for section in self.optimizer_sections.values():
            if isinstance(section, optimizers.NewtonOptions):
                return section
        return None

    def _newton_defaults(self, newton: optimizers.NewtonOptions) -> dict[str, Any]:
        """Supply full batches, Newton's step budget and sampling defaults.

        Its constant schedule is the section's own default.
        """
        defaults: dict[str, Any] = {"batch_size": -1}
        if "epochs" not in self.model_fields_set:
            defaults["iterations"] = newton.max_iter
            if "iterations" not in self.model_fields_set:
                defaults["epochs"] = None
        if self.warm_start_iterations is not None:
            defaults["warm_start_iterations"] = newton.max_iter
        if newton.initial_draws is not None:
            defaults["num_samples"] = newton.initial_draws
        return defaults

    @pydantic.model_validator(mode="before")
    @classmethod
    def _warn_on_unknown_keys(cls, data):
        """Warn about hyperparameter keys this config will discard.

        Args:
            data: The raw input, usually the caller's hyperparameter dict.

        Returns:
            The input unchanged.
        """
        # extra="ignore" means a renamed or misspelled key would otherwise
        # train with a silently different value than the caller asked for.
        if isinstance(data, dict):
            unknown = sorted(set(data) - set(cls.model_fields) - optimizers.LEGACY_KEYS)
            if unknown:
                warnings.warn(
                    f"{cls.__name__} ignores unknown hyperparameters: "
                    f"{', '.join(unknown)}.",
                    stacklevel=2,
                )
        return data

    def __str__(self):
        """Render the explicitly-set hyperparameters, one per aligned line.

        Only the fields the caller passed, since a config carries 85 and a
        caller typically sets under ten. ``repr`` keeps pydantic's flat form
        and ``model_dump`` the full mapping, so structured sinks are unchanged.
        """
        if not self.model_fields_set:
            return f"{type(self).__name__}: all {len(type(self).model_fields)} defaults"

        names = sorted(self.model_fields_set)
        width = max(len(name) for name in names)
        lines = [f"  {name:<{width}}  {getattr(self, name)}" for name in names]
        hidden = len(type(self).model_fields) - len(names)
        if hidden:
            lines.append(f"  ({hidden} defaults not shown; see model_dump())")
        return "\n".join(lines)


ConfigT = TypeVar("ConfigT", bound=DelphiConfig)
ModelT = TypeVar("ModelT", bound=pydantic.BaseModel)

Hyperparameters = Optional[Union[Mapping[str, Any], pydantic.BaseModel]]


def resolve(config_class: type[ModelT], hyperparameters: Hyperparameters) -> ModelT:
    """Return hyperparameters as a new instance of config_class.

    Callers mutate the configs they hold, so a passed instance is copied,
    never stored.

    Args:
        config_class: The config to return.
        hyperparameters: None, for every default; a mapping of field
            overrides; an instance of config_class or a subclass, copied
            shallowly; or an instance of a parent of config_class, whose
            explicitly set fields override config_class's defaults.

    Returns:
        A config_class instance the caller owns.

    Raises:
        errors.InvalidArgumentTypeError: If hyperparameters is any other type.
    """
    if hyperparameters is None:
        return config_class()
    if isinstance(hyperparameters, Mapping):
        return config_class(**hyperparameters)
    if isinstance(hyperparameters, config_class):
        return hyperparameters.model_copy()
    if isinstance(hyperparameters, pydantic.BaseModel) and issubclass(
        config_class, type(hyperparameters)
    ):
        return config_class(**hyperparameters.model_dump(exclude_unset=True))
    raise errors.InvalidArgumentTypeError(
        f"hyperparameters is type {type(hyperparameters).__name__}; expected "
        f"a mapping or a {config_class.__name__}."
    )

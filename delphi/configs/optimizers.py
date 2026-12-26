# Author: pstefanou12@
"""Optimizer options and the config fields that select them.

Each method has its own section, selected by a ``name``::

    {"optimizer": "sgd"}
    {"optimizer": {"name": "newton", "ridge": 1e-8}}
    {"optimizers": {"generator": {"name": "adam", "lr": 2e-4},
                    "discriminator": {"name": "adam", "lr": 1e-4}}}

A section validates only its own method's options, so Adam options on SGD
fail. A single optimizer has the role ``"main"``. ``OptimizerConfig`` also
translates the flat spellings that predate sections (``lr``, ``sgd_momentum``,
``newton_ridge``, ``scheduler``, ``fisher_mu``) into the section, with a
``DeprecationWarning``. After validation only sections exist: read them with
``optimizer_sections`` or ``options_as(SGDOptions)``, which are typed.
"""

from collections.abc import Mapping
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Literal,
    Optional,
    TypeVar,
    Union,
)
import warnings

import pydantic

from delphi.configs import schedulers

# Both coefficients are probabilities.
_Beta = Annotated[float, pydantic.Field(ge=0.0, le=1.0)]

MAIN_ROLE = "main"


class OptimizerOptions(pydantic.BaseModel):
    """Fields every optimizer section has.

    Attributes:
        name: The method, a ``constants.OptimizerType`` value or a name
            registered with ``DelphiModel.register_optimizer``.
        scheduler: The learning-rate scheduler; None holds the rate constant.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    # Fields the model reads rather than passing to the torch constructor.
    model_only: ClassVar[frozenset[str]] = frozenset({"name", "scheduler"})
    # Values this method takes over the estimator's, under explicit settings.
    method_defaults: ClassVar[Mapping[str, Any]] = {}
    # Whether averaging the iterates improves on the last: true of a noisy
    # descent, not of a method that converges, whose early ones only bias it.
    averages_iterates: ClassVar[bool] = True
    name: str
    scheduler: Optional[schedulers.Scheduler] = None

    @pydantic.field_validator("scheduler", mode="before")
    @classmethod
    def _scheduler_shorthand(cls, value: Any) -> Any:
        """Accept a scheduler's name for its default section."""
        if isinstance(value, str):
            value = {"name": value.lower()}
        if isinstance(value, Mapping) and value.get("name") not in schedulers.SCHEMAS:
            raise ValueError(f"Unsupported scheduler: {value.get('name')}")
        return value

    def kwargs(self) -> dict:
        """Return the keyword arguments of the torch constructor."""
        return self.model_dump(exclude=set(self.model_only), exclude_none=True)


class LearningRateOptions(OptimizerOptions):
    """Fields of the sections that take a learning rate.

    Attributes:
        lr: Learning rate.
    """

    lr: float = pydantic.Field(default=0.1, gt=0.0)


class SGDOptions(LearningRateOptions):
    """Options of torch.optim.SGD.

    Attributes:
        lr: Learning rate.
        momentum: Momentum coefficient.
        dampening: Dampening for momentum.
        weight_decay: L2 regularization weight.
        nesterov: Enable Nesterov momentum.
        maximize: Maximize the objective instead of minimizing.
        foreach: Use the foreach implementation when available.
        differentiable: Enable differentiable optimizer mode.
        fused: Use the fused implementation when available.
    """

    name: Literal["sgd"] = "sgd"
    momentum: float = pydantic.Field(default=0.0, ge=0.0)
    dampening: float = pydantic.Field(default=0.0, ge=0.0)
    weight_decay: float = pydantic.Field(default=0.0, ge=0.0)
    nesterov: bool = False
    maximize: bool = False
    foreach: Optional[bool] = None
    differentiable: bool = False
    fused: Optional[bool] = None


class AdamOptions(LearningRateOptions):
    """Options of torch.optim.Adam.

    Attributes:
        lr: Learning rate.
        betas: Coefficients for the first and second moment estimates.
        eps: Term added to the denominator for numerical stability. Unrelated
            to the estimators' ``eps``, the truncation criterion's constant.
        weight_decay: L2 regularization weight.
        amsgrad: Use the AMSGrad variant.
        maximize: Maximize the objective instead of minimizing.
        foreach: Use the foreach implementation when available.
        capturable: Allow capture in a CUDA graph.
        differentiable: Enable differentiable optimizer mode.
        fused: Use the fused implementation when available.
    """

    name: Literal["adam"] = "adam"
    betas: tuple[_Beta, _Beta] = (0.9, 0.999)
    eps: float = pydantic.Field(default=1e-8, ge=0.0)
    weight_decay: float = pydantic.Field(default=0.0, ge=0.0)
    amsgrad: bool = False
    maximize: bool = False
    foreach: Optional[bool] = None
    capturable: bool = False
    differentiable: bool = False
    fused: Optional[bool] = None


class AdamWOptions(AdamOptions):
    """Options of torch.optim.AdamW, which are Adam's."""

    name: Literal["adamw"] = "adamw"  # type: ignore[assignment]


class LBFGSOptions(LearningRateOptions):
    """Options of torch.optim.LBFGS.

    Attributes:
        lr: Learning rate.
        max_iter: Maximum iterations per optimization step.
        max_eval: Maximum function evaluations per step; None derives it.
        tolerance_grad: Termination tolerance on the gradient norm.
        tolerance_change: Termination tolerance on parameter change.
        history_size: Update history size.
        line_search_fn: Line search algorithm; None disables it.
    """

    name: Literal["lbfgs"] = "lbfgs"
    max_iter: int = pydantic.Field(default=20, ge=1)
    max_eval: Optional[int] = pydantic.Field(default=None, ge=1)
    tolerance_grad: float = pydantic.Field(default=1e-7, ge=0.0)
    tolerance_change: float = pydantic.Field(default=1e-9, ge=0.0)
    history_size: int = pydantic.Field(default=100, ge=1)
    line_search_fn: Optional[Literal["strong_wolfe"]] = None


class NewtonOptions(OptimizerOptions):
    """Options of delphi.optim.newton.Newton.

    Newton's own arguments are ``damping_threshold``, ``ridge`` and
    ``max_backtracks``; the rest
    are read by the model that supplies its curvature and tolerance. It
    defaults to full batches and a constant step.

    Attributes:
        max_iter: The run's iteration budget when ``iterations`` is unset;
            Newton converges in tens of steps rather than thousands.
        tolerance: The squared Newton decrement at or below which the run
            has converged; None takes the model's ``decrement_tolerance()``.
        tolerance_scale: The model's default tolerance as a multiple of its
            statistical scale, ``k / n`` for k parameters and n samples.
        initial_draws: Monte Carlo draws behind the first step's moments, for
            a model that samples them; None keeps the model's own
            ``num_samples``.
        damping_threshold: The Newton decrement above which steps are damped
            by ``1 / (1 + decrement)``.
        ridge: Relative diagonal shift. Zero disables regularization and the
            fallback for indefinite curvature.
        max_backtracks: Halvings of a step that raises the loss; zero accepts
            every step.
    """

    model_only: ClassVar[frozenset[str]] = frozenset(
        {
            "name",
            "scheduler",
            "max_iter",
            "tolerance",
            "tolerance_scale",
            "initial_draws",
        }
    )
    method_defaults: ClassVar[Mapping[str, Any]] = {"scheduler": None}
    averages_iterates: ClassVar[bool] = False
    name: Literal["newton"] = "newton"
    max_iter: int = pydantic.Field(default=30, ge=1)
    tolerance: Optional[float] = pydantic.Field(
        default=None, ge=0.0, allow_inf_nan=False
    )
    tolerance_scale: float = pydantic.Field(default=0.05, gt=0.0)
    initial_draws: Optional[int] = pydantic.Field(default=None, ge=1)
    damping_threshold: float = pydantic.Field(default=0.25, ge=0.0)
    ridge: float = pydantic.Field(default=1e-8, ge=0.0)
    max_backtracks: int = pydantic.Field(default=20, ge=0)

    def statistical_tolerance(self, num_params: int, num_samples: int) -> float:
        """Return the squared decrement negligible beside the sampling error.

        The squared decrement estimates twice the loss above the optimum,
        whose statistical scale is ``k / n``.

        Args:
            num_params: The parameters k.
            num_samples: The samples n.

        Returns:
            ``tolerance_scale * k / n``.
        """
        return self.tolerance_scale * num_params / num_samples


class CustomOptions(LearningRateOptions):
    """Options of a method registered with ``DelphiModel.register_optimizer``.

    Any further key is kept for the factory; a registered schema replaces
    this section when the model is built.

    Attributes:
        lr: Learning rate.
        weight_decay: L2 regularization weight.
    """

    model_config = pydantic.ConfigDict(extra="allow")

    weight_decay: float = pydantic.Field(default=0.0, ge=0.0)


SCHEMAS: dict[str, type[OptimizerOptions]] = {
    "sgd": SGDOptions,
    "adam": AdamOptions,
    "adamw": AdamWOptions,
    "lbfgs": LBFGSOptions,
    "newton": NewtonOptions,
}


def _tag(value: Any) -> str:
    """Return the union member a section belongs to."""
    name = value.get("name") if isinstance(value, Mapping) else value.name
    return name if name in SCHEMAS else "custom"


_Section = Annotated[
    Union[
        Annotated[SGDOptions, pydantic.Tag("sgd")],
        Annotated[AdamOptions, pydantic.Tag("adam")],
        Annotated[AdamWOptions, pydantic.Tag("adamw")],
        Annotated[LBFGSOptions, pydantic.Tag("lbfgs")],
        Annotated[NewtonOptions, pydantic.Tag("newton")],
        Annotated[CustomOptions, pydantic.Tag("custom")],
    ],
    pydantic.Discriminator(_tag),
]

if TYPE_CHECKING:
    # The accepted input spellings; validation resolves them to a section.
    Optimizer = Union[_Section, str, Mapping[str, Any]]
else:
    Optimizer = _Section

_Options = TypeVar("_Options", bound=OptimizerOptions)


def _resolved(value: Any) -> OptimizerOptions:
    """Return a validated section, which is never a raw input spelling."""
    if not isinstance(value, OptimizerOptions):
        raise TypeError(f"the optimizer {value!r} is not validated.")
    return value


_SHARED_LEGACY = (
    "lr",
    "weight_decay",
    "maximize",
    "foreach",
    "differentiable",
    "fused",
)
_LEGACY_OPTIMIZER_PREFIXES = {
    "sgd_": ("sgd",),
    "adam_": ("adam", "adamw"),
    "lbfgs_": ("lbfgs",),
    "newton_": ("newton",),
}


def _legacy_optimizer_keys() -> dict[str, tuple[tuple[str, ...], str]]:
    """Map each flat optimizer key to the methods it applies to and its field."""
    keys: dict[str, tuple[tuple[str, ...], str]] = {
        name: (tuple(SCHEMAS), name) for name in _SHARED_LEGACY
    }
    keys["momentum"] = (("sgd",), "momentum")
    keys["betas"] = (("adam", "adamw"), "betas")
    for prefix, methods in _LEGACY_OPTIMIZER_PREFIXES.items():
        schema = SCHEMAS[methods[0]]
        for field in schema.model_fields:
            if field not in _SHARED_LEGACY and field not in ("name", "scheduler"):
                keys[prefix + field] = (methods, field)
    return keys


def _legacy_scheduler_keys() -> dict[str, tuple[str, str]]:
    """Map each flat scheduler key to its scheduler and field."""
    keys = {}
    for name, schema in schedulers.SCHEMAS.items():
        for field in schema.model_fields:
            if field not in schema.model_only:
                keys[schedulers.LEGACY_PREFIXES[name] + field] = (name, field)
    return keys


LEGACY_OPTIMIZER_KEYS = _legacy_optimizer_keys()
LEGACY_SCHEDULER_KEYS = _legacy_scheduler_keys()
LEGACY_KEYS = frozenset(
    {*LEGACY_OPTIMIZER_KEYS, *LEGACY_SCHEDULER_KEYS}
    | {"scheduler", "constant", "warmup_steps", "newton_max_draws"}
)


def _section(value: Any) -> Any:
    """Return an optimizer's name or mapping as a mapping with a lowercase name."""
    if isinstance(value, str):
        return {"name": value.lower()}
    if isinstance(value, Mapping):
        if "name" not in value:
            raise ValueError("an optimizer section needs a name.")
        return {**value, "name": str(value["name"]).lower()}
    return value


def _merge_scheduler(default: Any, explicit: Any) -> Any:
    """Return the explicit scheduler, built on the default's when same method."""
    if (
        isinstance(default, Mapping)
        and isinstance(explicit, Mapping)
        and default.get("name") == explicit.get("name")
    ):
        return {**default, **explicit}
    return explicit


class OptimizerConfig(pydantic.BaseModel):
    """The optimizer fields of a training config.

    Attributes:
        optimizer: The single optimizer, role ``"main"``. Omit both fields to
            use the estimator's default.
        optimizers: Optimizers keyed by role, for a model with several;
            exclusive with ``optimizer``.
    """

    model_config = pydantic.ConfigDict(extra="ignore")

    # The method an estimator uses when none is selected.
    default_optimizer: ClassVar[str] = "sgd"
    # Estimator defaults per method, under "*" for all of them; fields a
    # method lacks are skipped.
    optimizer_defaults: ClassVar[Mapping[str, Mapping[str, Any]]] = {}

    optimizer: Optional[Optimizer] = None
    optimizers: Optional[dict[str, Optimizer]] = None

    @classmethod
    def estimator_defaults(cls, name: str) -> dict[str, Any]:
        """Return the estimator's default options for a method.

        Args:
            name: The method.

        Returns:
            The ``"*"`` defaults updated by those of ``name``.
        """
        defaults = cls.optimizer_defaults
        return {**defaults.get("*", {}), **defaults.get(name, {})}

    @pydantic.model_validator(mode="before")
    @classmethod
    def _translate_flat_spellings(cls, data: Any) -> Any:
        """Move flat optimizer and scheduler fields into the section.

        Args:
            data: The raw input; never modified.

        Returns:
            The input with the section in place of the flat fields.

        Raises:
            ValueError: If flat fields come with a section.
        """
        if not isinstance(data, Mapping):
            return data
        data = dict(data)
        if "newton_max_draws" in data:
            warnings.warn(
                "newton_max_draws is deprecated; use max_draws.",
                DeprecationWarning,
                stacklevel=2,
            )
            data.setdefault("max_draws", data.pop("newton_max_draws"))
        legacy = sorted(LEGACY_KEYS.intersection(data) - {"newton_max_draws"})
        if "optimizers" in data and data["optimizers"] is not None:
            data["optimizers"] = {
                role: _section(value) for role, value in data["optimizers"].items()
            }
        given = data.get("optimizer")
        if "optimizer" in data:
            data["optimizer"] = _section(given)
        if not legacy:
            return data
        if data.get("optimizers") is not None or not (
            given is None or isinstance(given, str)
        ):
            raise ValueError(
                f"set {', '.join(legacy)} inside the optimizer section, not beside it."
            )
        warnings.warn(
            f"{', '.join(legacy)} are deprecated spellings; set them in the "
            'optimizer section, as {"optimizer": {"name": ..., ...}}.',
            DeprecationWarning,
            stacklevel=2,
        )
        data["optimizer"] = cls._section_from_flat(data, data.get("optimizer"))
        for key in legacy:
            data.pop(key)
        return data

    @classmethod
    def _section_from_flat(
        cls, data: Mapping[str, Any], given: Optional[Mapping[str, Any]]
    ) -> dict[str, Any]:
        """Build the section the flat fields in ``data`` describe."""
        name = given["name"] if given else cls.default_optimizer
        section: dict[str, Any] = {"name": name}
        for key, (methods, field) in LEGACY_OPTIMIZER_KEYS.items():
            if key in data and name in methods:
                section[field] = data[key]
        if name not in SCHEMAS:
            for key in _SHARED_LEGACY:
                if key in data:
                    section[key] = data[key]
        scheduler = cls._scheduler_from_flat(data, name)
        if scheduler != "unset":
            section["scheduler"] = scheduler
        return section

    @classmethod
    def _scheduler_from_flat(cls, data: Mapping[str, Any], method: str) -> Any:
        """Return the scheduler the flat fields describe, or ``"unset"``."""
        default = cls.estimator_defaults(method).get("scheduler")
        if "scheduler" in data:
            default = data["scheduler"]
        if isinstance(default, Mapping):
            default = default["name"]
        scheduler = str(default).lower() if default else None
        fields = {
            field: data[key]
            for key, (owner, field) in LEGACY_SCHEDULER_KEYS.items()
            if key in data and owner == scheduler
        }
        if "warmup_steps" in data:
            fields["warmup_steps"] = data["warmup_steps"]
        if data.get("constant") or (scheduler is None and "scheduler" in data):
            return None
        if "scheduler" in data or fields:
            return {"name": scheduler, **fields} if scheduler else None
        return "unset"

    def resolve_optimizers(self) -> None:
        """Validate the exclusive fields and fill in the estimator's defaults.

        Each section becomes the estimator's defaults for its method, then
        the method's own, then the fields the caller set, which stay the
        section's ``model_fields_set``.

        Raises:
            ValueError: If both fields are set, or ``optimizers`` is empty.
        """
        if self.optimizers is not None and self.optimizer is not None:
            raise ValueError("set optimizer or optimizers, not both.")
        if self.optimizers is not None:
            if not self.optimizers:
                raise ValueError("optimizers needs at least one role.")
            resolved = {
                role: self._layer(_resolved(section))
                for role, section in self.optimizers.items()
            }
            object.__setattr__(self, "optimizers", resolved)
            return
        section = None if self.optimizer is None else _resolved(self.optimizer)
        if section is None:
            section = SCHEMAS[self.default_optimizer]()  # type: ignore[call-arg]
            object.__setattr__(section, "__pydantic_fields_set__", set())
        object.__setattr__(self, "optimizer", self._layer(section))

    @classmethod
    def _layer(
        cls,
        explicit: OptimizerOptions,
        schema: Optional[type[OptimizerOptions]] = None,
    ) -> OptimizerOptions:
        """Return a section under the estimator and method defaults.

        Args:
            explicit: The section, whose set fields win.
            schema: The class to return; the section's own when None.
        """
        schema = schema or type(explicit)
        merged: dict[str, Any] = {
            key: value
            for key, value in cls.estimator_defaults(explicit.name).items()
            if key in schema.model_fields
        }
        merged.update(schema.method_defaults)
        set_by_caller = explicit.model_dump(exclude_unset=True)
        if "scheduler" in set_by_caller:
            set_by_caller["scheduler"] = _merge_scheduler(
                merged.get("scheduler"), set_by_caller["scheduler"]
            )
        merged.update(set_by_caller)
        merged["name"] = explicit.name
        layered = schema.model_validate(merged)
        object.__setattr__(
            layered, "__pydantic_fields_set__", set(explicit.model_fields_set)
        )
        return layered

    def adopt_schema(self, role: str, schema: type[OptimizerOptions]) -> None:
        """Revalidate a role's section as a registered method's options.

        Args:
            role: The optimizer's role.
            schema: The method's options class.

        Raises:
            ValidationError: If the section does not fit the schema.
        """
        section = self._layer(self.optimizer_sections[role], schema)
        if self.optimizers is None:
            object.__setattr__(self, "optimizer", section)
        else:
            self.optimizers[role] = section  # type: ignore[assignment]

    @property
    def optimizer_sections(self) -> dict[str, OptimizerOptions]:
        """The sections by role: ``{"main": optimizer}`` or ``optimizers``."""
        if self.optimizers is not None:
            return {r: _resolved(s) for r, s in self.optimizers.items()}
        if self.optimizer is None:
            raise RuntimeError("the optimizer sections are not resolved yet.")
        return {MAIN_ROLE: _resolved(self.optimizer)}

    def options_as(self, cls: type[_Options], role: str = MAIN_ROLE) -> _Options:
        """Return a role's section as a given options class.

        Args:
            cls: The expected options class; subclasses match.
            role: The optimizer's role.

        Returns:
            The section, typed as ``cls``.

        Raises:
            KeyError: If the config has no such role.
            TypeError: If the section is not a ``cls``.
        """
        section = self.optimizer_sections[role]
        if not isinstance(section, cls):
            raise TypeError(
                f"the {role!r} optimizer is {type(section).__name__}, "
                f"not {cls.__name__}."
            )
        return section

    def model_copy(self, *, update=None, deep: bool = False):  # type: ignore[override]
        """Copy the config and its sections, which a caller may edit.

        Args:
            update: Fields to replace, as in pydantic.
            deep: Copy every field, as in pydantic.

        Returns:
            The copy.
        """
        copy = super().model_copy(update=update, deep=deep)
        if not deep:
            if copy.optimizer is not None:
                object.__setattr__(
                    copy, "optimizer", _resolved(copy.optimizer).model_copy(deep=True)
                )
            if copy.optimizers is not None:
                object.__setattr__(
                    copy,
                    "optimizers",
                    {
                        r: _resolved(s).model_copy(deep=True)
                        for r, s in copy.optimizers.items()
                    },
                )
        return copy

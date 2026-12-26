# Author: pstefanou12@
"""Optimizer configs and the fields that select them.

Each method has its own section, selected by a ``name``::

    {"optimizer": "sgd"}
    {"optimizer": {"name": "newton", "ridge": 1e-8}}
    {"optimizers": {"generator": {"name": "adam", "lr": 2e-4},
                    "discriminator": {"name": "adam", "lr": 1e-4}}}

A section validates only its own method's fields, so Adam fields on SGD
fail. A single optimizer has the role ``"main"``. Read the sections with
``optimizer_sections`` or ``config_as(SGDConfig)``, which are typed.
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

import pydantic

from delphi.configs import schedulers

# Both coefficients are probabilities.
_Beta = Annotated[float, pydantic.Field(ge=0.0, le=1.0)]

MAIN_ROLE = "main"


class OptimizerConfig(pydantic.BaseModel):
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


class LearningRateConfig(OptimizerConfig):
    """Fields of the sections that take a learning rate.

    Attributes:
        lr: Learning rate.
    """

    lr: float = pydantic.Field(default=0.1, gt=0.0)


class SGDConfig(LearningRateConfig):
    """Configuration of torch.optim.SGD.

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


class AdamConfig(LearningRateConfig):
    """Configuration of torch.optim.Adam.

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


class AdamWConfig(AdamConfig):
    """Configuration of torch.optim.AdamW, whose fields are Adam's."""

    name: Literal["adamw"] = "adamw"  # type: ignore[assignment]


class LBFGSConfig(LearningRateConfig):
    """Configuration of torch.optim.LBFGS.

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


class NewtonConfig(OptimizerConfig):
    """Configuration of delphi.optim.newton.Newton.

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


class CustomConfig(LearningRateConfig):
    """Configuration of a method registered with ``DelphiModel.register_optimizer``.

    Any further key is kept for the factory; a registered schema replaces
    this section when the model is built.

    Attributes:
        lr: Learning rate.
        weight_decay: L2 regularization weight.
    """

    model_config = pydantic.ConfigDict(extra="allow")

    weight_decay: float = pydantic.Field(default=0.0, ge=0.0)


SCHEMAS: dict[str, type[OptimizerConfig]] = {
    "sgd": SGDConfig,
    "adam": AdamConfig,
    "adamw": AdamWConfig,
    "lbfgs": LBFGSConfig,
    "newton": NewtonConfig,
}


# Every built-in section's fields, to catch one set outside its section.
SECTION_FIELDS: frozenset[str] = frozenset().union(
    *(schema.model_fields for schema in SCHEMAS.values())
)


def _tag(value: Any) -> str:
    """Return the union member a section belongs to."""
    name = value.get("name") if isinstance(value, Mapping) else value.name
    return name if name in SCHEMAS else "custom"


_Section = Annotated[
    Union[
        Annotated[SGDConfig, pydantic.Tag("sgd")],
        Annotated[AdamConfig, pydantic.Tag("adam")],
        Annotated[AdamWConfig, pydantic.Tag("adamw")],
        Annotated[LBFGSConfig, pydantic.Tag("lbfgs")],
        Annotated[NewtonConfig, pydantic.Tag("newton")],
        Annotated[CustomConfig, pydantic.Tag("custom")],
    ],
    pydantic.Discriminator(_tag),
]

if TYPE_CHECKING:
    # The accepted input spellings; validation resolves them to a section.
    Optimizer = Union[_Section, str, Mapping[str, Any]]
else:
    Optimizer = _Section

_OptimizerConfigT = TypeVar("_OptimizerConfigT", bound=OptimizerConfig)


def _resolved(value: Any) -> OptimizerConfig:
    """Return a validated section, which is never a raw input spelling."""
    if not isinstance(value, OptimizerConfig):
        raise TypeError(f"the optimizer {value!r} is not validated.")
    return value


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


class OptimizerFieldsConfig(pydantic.BaseModel):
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
        """Return the estimator's default fields for a method.

        Args:
            name: The method.

        Returns:
            The ``"*"`` defaults updated by those of ``name``.
        """
        defaults = cls.optimizer_defaults
        return {**defaults.get("*", {}), **defaults.get(name, {})}

    @pydantic.field_validator("optimizer", mode="before")
    @classmethod
    def _name_optimizer(cls, value: Any) -> Any:
        """Accept a method's name for its default section."""
        return _section(value)

    @pydantic.field_validator("optimizers", mode="before")
    @classmethod
    def _name_optimizers(cls, value: Any) -> Any:
        """Accept a method's name for each role's default section."""
        if not isinstance(value, Mapping):
            return value
        return {role: _section(section) for role, section in value.items()}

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
        explicit: OptimizerConfig,
        schema: Optional[type[OptimizerConfig]] = None,
    ) -> OptimizerConfig:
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

    def adopt_schema(self, role: str, schema: type[OptimizerConfig]) -> None:
        """Revalidate a role's section as a registered method's config.

        Args:
            role: The optimizer's role.
            schema: The method's config class.

        Raises:
            ValidationError: If the section does not fit the schema.
        """
        section = self._layer(self.optimizer_sections[role], schema)
        if self.optimizers is None:
            object.__setattr__(self, "optimizer", section)
        else:
            self.optimizers[role] = section  # type: ignore[assignment]

    @property
    def optimizer_sections(self) -> dict[str, OptimizerConfig]:
        """The sections by role: ``{"main": optimizer}`` or ``optimizers``."""
        if self.optimizers is not None:
            return {r: _resolved(s) for r, s in self.optimizers.items()}
        if self.optimizer is None:
            raise RuntimeError("the optimizer sections are not resolved yet.")
        return {MAIN_ROLE: _resolved(self.optimizer)}

    def config_as(
        self, cls: type[_OptimizerConfigT], role: str = MAIN_ROLE
    ) -> _OptimizerConfigT:
        """Return a role's section as a given config class.

        Args:
            cls: The expected config class; subclasses match.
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

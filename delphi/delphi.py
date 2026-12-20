# Author: pstefanou12@
"""Parent class for models to train in the delphi trainer."""

from collections.abc import Callable, Mapping
import dataclasses
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Optional, Union, cast
import warnings

import torch as ch
import torch.optim
import torch.optim.lr_scheduler
import torch.utils.data

from delphi.base import errors
from delphi.configs import base
from delphi.configs import optimizers as optimizers_configs
from delphi.configs import schedulers as schedulers_configs
from delphi.optim import newton
from delphi.optim.lr_scheduler import fisher, inverse_time
import delphi.training
from delphi.utils import constants, helpers

if TYPE_CHECKING:
    from delphi import callbacks as callbacks_module
    import delphi.trainer

ModelStopReason = delphi.training.ModelStopReason


@dataclasses.dataclass(frozen=True)
class OptimizerEntry:
    """A selectable optimizer: its factory, options schema and stopping tests.

    Attributes:
        factory: ``(model, params, options)`` when ``schema`` is set, else
            ``(model, params)``; returns the optimizer.
        schema: Options validated for the method; None for a factory that
            takes none.
        stop: Names of the default stopping criteria.
        metrics: Names of the measurements the optimizer exports each update,
            beyond the algorithm's ``grad_norm`` and ``loss``. A criterion
            reading another name fails before training.
    """

    factory: Callable
    schema: Optional[type[optimizers_configs.OptimizerOptions]] = None
    stop: tuple[str, ...] = ()
    metrics: tuple[str, ...] = ()


def _torch_factory(target: type) -> Callable:
    """Return the factory of a torch optimizer built from its section."""

    def factory(model, params, options):  # pylint: disable=unused-argument
        return target(params, **options.kwargs())

    return factory


def _newton_factory(model, params, options):
    """Build Newton on the model's curvature."""
    return newton.Newton(params, model.optimizer_hessian(), **options.kwargs())


OPTIMIZERS: dict[str, OptimizerEntry] = {
    constants.OptimizerType.SGD: OptimizerEntry(
        _torch_factory(torch.optim.SGD),
        optimizers_configs.SGDOptions,
        ("gradient_norm",),
    ),
    constants.OptimizerType.ADAM: OptimizerEntry(
        _torch_factory(torch.optim.Adam),
        optimizers_configs.AdamOptions,
        ("gradient_norm",),
    ),
    constants.OptimizerType.ADAMW: OptimizerEntry(
        _torch_factory(torch.optim.AdamW),
        optimizers_configs.AdamWOptions,
        ("gradient_norm",),
    ),
    constants.OptimizerType.LBFGS: OptimizerEntry(
        _torch_factory(torch.optim.LBFGS),
        optimizers_configs.LBFGSOptions,
        ("loss_change",),
    ),
    constants.OptimizerType.NEWTON: OptimizerEntry(
        _newton_factory,
        optimizers_configs.NewtonOptions,
        ("decrement",),
        newton.Newton.metric_names,
    ),
}
# Each torch class paired with the options of its section.
SCHEDULER_SECTIONS: dict[
    constants.SchedulerType, tuple[type, type[schedulers_configs.SchedulerOptions]]
] = {
    constants.SchedulerType.STEP: (
        torch.optim.lr_scheduler.StepLR,
        schedulers_configs.StepLROptions,
    ),
    constants.SchedulerType.MULTI_STEP: (
        torch.optim.lr_scheduler.MultiStepLR,
        schedulers_configs.MultiStepLROptions,
    ),
    constants.SchedulerType.EXPONENTIAL: (
        torch.optim.lr_scheduler.ExponentialLR,
        schedulers_configs.ExponentialLROptions,
    ),
    constants.SchedulerType.COSINE: (
        torch.optim.lr_scheduler.CosineAnnealingLR,
        schedulers_configs.CosineLROptions,
    ),
    constants.SchedulerType.LINEAR: (
        torch.optim.lr_scheduler.LinearLR,
        schedulers_configs.LinearLROptions,
    ),
    constants.SchedulerType.CYCLIC: (
        torch.optim.lr_scheduler.CyclicLR,
        schedulers_configs.CyclicLROptions,
    ),
    constants.SchedulerType.REDUCE_ON_PLATEAU: (
        torch.optim.lr_scheduler.ReduceLROnPlateau,
        schedulers_configs.PlateauLROptions,
    ),
    constants.SchedulerType.INVERSE_TIME: (
        inverse_time.InverseTimeLR,
        schedulers_configs.InverseTimeLROptions,
    ),
    constants.SchedulerType.FISHER: (
        fisher.FisherLR,
        schedulers_configs.FisherLROptions,
    ),
}


class DelphiModel(ch.nn.Module, Generic[base.ConfigT]):  # pylint: disable=too-many-instance-attributes,abstract-method
    """Parent/abstract class for models to be passed into the trainer.

    Concrete subclasses must define a ``defaults`` class attribute pointing to
    their Pydantic config class::

        class MyModel(DelphiModel[MyConfig]):
            defaults = MyConfig

    Subclasses may also register custom optimizers via the class-level registry::

        DelphiModel.register_optimizer(
            "rmsprop",
            lambda model, params, options: RMSprop(params, lr=options.lr),
            schema=RMSpropOptions,
        )

    A factory registered on ``DelphiModel`` is available to every model; one
    registered on a subclass applies only to that subclass and its children.
    A model that builds its own optimizers, such as a GAN, overrides
    ``configure_optimizers`` to return them by role and drives the updates
    from ``train_batch``.
    """

    _OPTIMIZER_REGISTRY: ClassVar[dict[str, OptimizerEntry]] = {}

    defaults: type[base.ConfigT]

    # A model whose train_batch makes every update itself, as a solver
    # taking Newton steps does, needs no optimizer; the trainer builds none.
    owns_updates: ClassVar[bool] = False

    def __init__(
        self,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize DelphiModel.

        Args:
            hyperparameters: Overrides of the ``defaults`` config's fields,
                as a mapping or a config instance (see ``base.resolve``),
                stored as ``self.hyperparameters``; None keeps every default.
            generator: The source of the model's randomness; None draws from
                torch's default generator, so a fit is then reproducible
                only under ``torch.manual_seed``.

        Raises:
            errors.InvalidArgumentTypeError: If hyperparameters is neither None,
                a mapping, nor a config ``base.resolve`` accepts.
        """
        super().__init__()
        self.hyperparameters = base.resolve(
            self.defaults, hyperparameters
        ).training_config()
        if (
            self.defaults.model_fields["dtype"].default == "float64"
            and self.hyperparameters.dtype == "float32"
        ):
            warnings.warn(
                f"{type(self).__name__} runs in float64 by default; in float32 "
                "it may stop at its iteration budget short of its tolerance, "
                "so check converged_.",
                stacklevel=2,
            )

        self.generator = generator
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.schedule: Optional[torch.optim.lr_scheduler.LRScheduler] = None
        self.schedules: dict[str, Optional[torch.optim.lr_scheduler.LRScheduler]] = {}
        # Set while make_optimizer_and_schedule builds a stage.
        self._stage: Optional[base.DelphiConfig] = None
        self._warm_start = False
        self._roles_read: set[str] = set()

        self.criterion: Optional[Callable] = None
        self.criterion_params: list = []
        # The objective of the warm start, which runs only when the config
        # sets a warm-start budget: a criterion with its parameters bound.
        self.warm_start_criterion: Optional[Callable] = None
        # The warm-start criterion's Hessian, which the fisher scheduler needs
        # during the stage; ``hessian`` belongs to the main criterion.
        self.warm_start_hessian: Optional[Callable[..., ch.Tensor]] = None
        self.model: Optional[ch.nn.Module] = None
        # Every optimizer by role; ``optimizer`` is the "main" one.
        self.optimizers: dict[str, torch.optim.Optimizer] = {}
        self.procedure: Optional[delphi.training.ProcedureResult] = None
        self.trainer: Optional[delphi.trainer.Trainer] = None
        self._adopt_registered_schemas()

    @property
    def dtype(self) -> ch.dtype:
        """The floating dtype the config's ``dtype`` names."""
        return getattr(ch, self.hyperparameters.dtype)

    @property
    def converged_(self) -> bool:
        """Whether the last fit's final phase met a convergence criterion."""
        return self.procedure is not None and self.procedure.converged

    def parameter_groups(self) -> list[dict]:
        """Return optimizer parameter groups.

        Override to assign different hyperparameters (e.g. learning rate or
        weight decay) to different subsets of the model's parameters::

            def parameter_groups(self):
                return [
                    {"params": list(self.backbone.parameters()), "lr": 1e-4},
                    {"params": list(self.head.parameters()), "lr": 1e-3},
                ]

        Returns:
            List of parameter-group dicts accepted by ``torch.optim.Optimizer``.
            The default implementation wraps all trainable parameters in a
            single group with no extra hyperparameters.
        """
        return [{"params": list(self.parameters())}]

    def parameter_groups_for(self, role: str) -> list[dict]:
        """Return the parameter groups of the optimizer with this role.

        The default gives ``parameter_groups()`` to the ``"main"`` role. A
        model whose config names several roles, and builds them from
        ``configure_optimizers`` by default, overrides this to divide its
        parameters among them.

        Args:
            role: The optimizer's role.

        Returns:
            Parameter groups accepted by ``torch.optim.Optimizer``.

        Raises:
            errors.InvalidArgumentValueError: If the role is not ``"main"``.
        """
        if role != optimizers_configs.MAIN_ROLE:
            raise errors.InvalidArgumentValueError(
                f"{type(self).__name__} does not say which parameters the "
                f"{role!r} optimizer updates; override parameter_groups_for "
                "or configure_optimizers."
            )
        return self.parameter_groups()

    def optimizer_options(
        self, role: str = optimizers_configs.MAIN_ROLE
    ) -> optimizers_configs.OptimizerOptions:
        """Return the active stage's options for one optimizer role.

        A ``configure_optimizers`` override reads its options here. The
        scheduler of a role is built only for roles read, and a config
        section no override reads is rejected as unused.

        Args:
            role: The optimizer's role.

        Returns:
            The role's section of the stage's config.

        Raises:
            errors.InvalidArgumentValueError: If the config has no such role.
        """
        sections = self._stage_config().optimizer_sections
        if role not in sections:
            raise errors.InvalidArgumentValueError(
                f"the config has no {role!r} optimizer; its roles are "
                f"{sorted(sections)}."
            )
        self._roles_read.add(role)
        return sections[role]

    def optimizer_hessian(self) -> Callable:
        """Return the curvature Newton reads for the active stage.

        Returns:
            ``warm_start_hessian`` in the warm start, else ``hessian``.

        Raises:
            errors.InvalidArgumentValueError: If the model lacks it.
        """
        return self._model_method(
            "warm_start_hessian" if self._warm_start else "hessian"
        )

    def configure_optimizers(
        self,
    ) -> Optional[Union[torch.optim.Optimizer, Mapping[str, torch.optim.Optimizer]]]:
        """Build the optimizers the stage's config selects.

        Override to construct them in Python: return one optimizer, a mapping
        from role to optimizer, or None for a solver that owns its updates.
        The default builds each config section from ``parameter_groups_for``
        through its registry entry.

        Returns:
            The optimizer of a single ``"main"`` role, else a mapping by role.
        """
        built = {}
        for role in self._stage_config().optimizer_sections:
            options = self.optimizer_options(role)
            entry = self._optimizer_entry(options.name)
            groups = self.parameter_groups_for(role)
            if entry.schema is None:
                built[role] = entry.factory(self, groups)
            else:
                built[role] = entry.factory(self, groups, options)
        if list(built) == [optimizers_configs.MAIN_ROLE]:
            return built[optimizers_configs.MAIN_ROLE]
        return built

    def make_optimizer_and_schedule(
        self,
        checkpoint: Optional[dict] = None,
        warm_start: bool = False,
        *,
        hp: Optional[base.DelphiConfig] = None,
    ) -> tuple[
        Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LRScheduler]
    ]:
        """Create and store the optimizers and their learning-rate schedulers.

        Calls ``configure_optimizers``, stores the result in ``optimizers``
        by role (``optimizer`` and ``schedule`` are the ``"main"`` ones) and
        builds a scheduler for each role whose options were read.

        Args:
            checkpoint: Optional dict containing optimizer/scheduler state to restore.
            hp: Active stage settings. Direct calls use the estimator defaults.
            warm_start: Whether the run is the warm start, which trains
                ``warm_start_criterion`` instead of the model's own.

        Returns:
            Tuple of the ``"main"`` optimizer and scheduler, None where the
            model has none.

        Raises:
            ValueError: If an override of ``configure_optimizers`` leaves a
                configured optimizer unused, or a scheduler cannot be built.
        """
        if hp is None:
            hp = self.hyperparameters
        main = hp.optimizer_sections.get(optimizers_configs.MAIN_ROLE)
        if (
            warm_start
            and self.warm_start_hessian is None
            and main is not None
            and main.scheduler is not None
            and main.scheduler.name == constants.SchedulerType.FISHER
        ):
            raise ValueError(
                f"{self} warm-starts under the fisher scheduler but has no "
                "warm_start_hessian; its hessian belongs to the main criterion."
            )
        self._stage, self._warm_start, self._roles_read = hp, warm_start, set()
        try:
            built = self.configure_optimizers()
            self._reject_unused_options(hp)
        finally:
            self._stage = None

        if built is None:
            built = {}
        elif isinstance(built, torch.optim.Optimizer):
            built = {optimizers_configs.MAIN_ROLE: built}
        self.optimizers = dict(built)
        for optimizer in self.optimizers.values():
            optimizer.register_step_pre_hook(self.step_pre_hook)
            optimizer.register_step_post_hook(self.step_post_hook)

        self.optimizer = self.optimizers.get(optimizers_configs.MAIN_ROLE)
        sections = hp.optimizer_sections
        hessian = self._choose_schedule_hessian(warm_start)
        self.schedules = {
            role: self._create_scheduler(
                hp, self.optimizers[role], sections[role].scheduler, hessian
            )
            for role in self._roles_read & self.optimizers.keys()
        }
        self.schedule = self.schedules.get(optimizers_configs.MAIN_ROLE)

        if checkpoint:
            self._load_checkpoint(checkpoint)

        return self.optimizer, self.schedule

    def _stage_config(self) -> base.DelphiConfig:
        """Return the config of the stage being built, else the model's."""
        return self._stage if self._stage is not None else self.hyperparameters

    def _reject_unused_options(self, hp: base.DelphiConfig) -> None:
        """Reject explicit optimizer options that no optimizer was built from.

        Only an override of ``configure_optimizers`` can leave options unused.

        Raises:
            ValueError: If the config sets optimizers an override ignored.
        """
        if type(self).configure_optimizers is DelphiModel.configure_optimizers:
            return
        if not {"optimizer", "optimizers"} & hp.model_fields_set:
            return
        unused = sorted(hp.optimizer_sections.keys() - self._roles_read)
        if unused:
            raise ValueError(
                f"{type(self).__name__}.configure_optimizers ignores the "
                f"configured optimizers {unused}; remove them from the "
                "hyperparameters, or read them with optimizer_options()."
            )

    def _choose_schedule_hessian(
        self, warm_start: bool
    ) -> Optional[Callable[..., ch.Tensor]]:
        """Return the Hessian the fisher schedule reads; None reads ``hessian``.

        A preconditioned model overrides this to set up its preconditioner
        and return the Hessian in the whitened coordinates.

        """
        if not warm_start:
            return None
        return self.warm_start_hessian

    @classmethod
    def register_optimizer(
        cls,
        name: str,
        factory: Callable,
        schema: Optional[type[optimizers_configs.OptimizerOptions]] = None,
        stop: tuple[str, ...] = (),
        metrics: tuple[str, ...] = (),
    ) -> None:
        """Register an optimizer selectable by name.

        Args:
            name: Lowercase optimizer name (e.g. ``"adamw"``).
            factory: Callable ``(model, params) -> Optimizer`` where ``model``
                is the ``DelphiModel`` instance and ``params`` the parameter
                groups to optimize; with a ``schema``, ``(model, params,
                options)`` where ``options`` is the validated section.
            schema: Options of the method, validated when the model is built;
                None accepts ``lr``, ``weight_decay`` and any further key.
            stop: Names of the method's default stopping criteria.
            metrics: Names of the measurements the optimizer exports.
        """
        # Write into this class's own registry, creating it on first use, so
        # the entry does not leak to sibling classes or up to the base.
        if "_OPTIMIZER_REGISTRY" not in cls.__dict__:
            cls._OPTIMIZER_REGISTRY = {}
        cls._OPTIMIZER_REGISTRY[name.lower()] = OptimizerEntry(
            factory, schema, stop, metrics
        )

    def _optimizer_entry(self, name: str) -> "OptimizerEntry":
        """Return the entry registered for name, searching base classes.

        Resolving along the MRO rather than copying at class-definition time
        means a factory registered on ``DelphiModel`` reaches models defined before
        the registration -- the usual case in a notebook -- while a factory
        registered on one model stays with it. Registrations win over the
        built-ins, so a built-in name can be replaced.

        Args:
            name: Lowercase optimizer name.

        Returns:
            The entry.

        Raises:
            ValueError: If the name is neither registered nor built in.
        """
        for klass in type(self).__mro__:
            registry = klass.__dict__.get("_OPTIMIZER_REGISTRY")
            if registry and name in registry:
                return registry[name]
        if name in OPTIMIZERS:
            return OPTIMIZERS[name]
        raise ValueError(f"Unsupported optimizer: {name}")

    def _adopt_registered_schemas(self) -> None:
        """Validate each section against the schema registered for its method."""
        for role, section in self.hyperparameters.optimizer_sections.items():
            try:
                entry = self._optimizer_entry(section.name)
            except ValueError:
                continue
            if entry.schema is not None and not isinstance(section, entry.schema):
                section = entry.schema.model_validate(
                    section.model_dump(exclude_unset=True)
                )
                if role == optimizers_configs.MAIN_ROLE:
                    object.__setattr__(self.hyperparameters, "optimizer", section)
                elif self.hyperparameters.optimizers is not None:
                    self.hyperparameters.optimizers[role] = section  # type: ignore[assignment]

    def _model_method(self, name: str) -> Callable:
        """Return the model's method name, which an optimizer needs.

        Newton needs ``hessian`` (``warm_start_hessian`` in the warm start)
        and, unless its ``tolerance`` is set, ``decrement_tolerance``.

        Raises:
            errors.InvalidArgumentValueError: If the model lacks the method.
        """
        # nn.Module.__getattr__ types every attribute as a Tensor.
        method = cast(Optional[Callable], getattr(self, name, None))
        if not callable(method):
            raise errors.InvalidArgumentValueError(
                f"{type(self).__name__} has no {name}, which the "
                f"{self._get_optimizer_type()} optimizer needs."
            )
        return method

    def _get_optimizer_type(self) -> str:
        """Return the main optimizer's method name from hyperparameters."""
        return next(iter(self.hyperparameters.optimizer_sections.values())).name

    @property
    def required_criterion(self) -> Callable:
        """Return the loss criterion, which a subclass must already have set.

        Returns:
            The criterion callable.

        Raises:
            RuntimeError: If no criterion has been set on this model.
        """
        if self.criterion is None:
            raise RuntimeError("criterion has not been set on this model.")
        return self.criterion

    @property
    def required_optimizer(self) -> torch.optim.Optimizer:
        """Return the optimizer, which must already have been created.

        Returns:
            The optimizer built by ``make_optimizer_and_schedule``.

        Raises:
            RuntimeError: If the optimizer has not been created yet.
        """
        if self.optimizer is None:
            raise RuntimeError(
                "optimizer has not been created; "
                "make_optimizer_and_schedule must run before training."
            )
        return self.optimizer

    def _create_scheduler(
        self,
        hp: base.DelphiConfig,
        optimizer: torch.optim.Optimizer,
        options: Optional[schedulers_configs.SchedulerOptions],
        hessian: Optional[Callable[..., ch.Tensor]] = None,
    ) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
        """Create the learning-rate scheduler of one optimizer, or None.

        Args:
            hp: The stage's config, whose budget sets the decay horizons.
            optimizer: The optimizer to schedule.
            options: Its scheduler section; None holds the rate constant.
            hessian: The Hessian to read; ``self.hessian`` when None.
        """
        if options is None:
            return None
        base_schedule = self._build_scheduler(hp, optimizer, options, hessian)
        return self._with_warmup(optimizer, options, base_schedule)

    def _build_scheduler(
        self,
        hp: base.DelphiConfig,
        optimizer: torch.optim.Optimizer,
        options: schedulers_configs.SchedulerOptions,
        hessian: Optional[Callable[..., ch.Tensor]] = None,
    ):
        """Build a scheduler from its section.

        Args:
            hp: The stage's config.
            optimizer: The optimizer to schedule.
            options: The scheduler's section; its name keys ``SCHEDULER_SECTIONS``.
            hessian: The Hessian to read; ``self.hessian`` when None.

        Returns:
            The constructed scheduler.
        """
        target, _ = SCHEDULER_SECTIONS[constants.SchedulerType(options.name)]
        kwargs = options.kwargs()

        # These cannot come from a section: the horizon is the trainer's, and
        # CyclicLR's max_lr is only known once the optimizer exists.
        if options.name == constants.SchedulerType.COSINE:
            kwargs["T_max"] = self._schedule_horizon(hp, options.name)
        elif options.name == constants.SchedulerType.LINEAR:
            kwargs["total_iters"] = self._schedule_horizon(hp, options.name)
        elif options.name == constants.SchedulerType.CYCLIC:
            kwargs.setdefault("max_lr", optimizer.param_groups[0]["lr"])
            kwargs["cycle_momentum"] = False
        elif options.name == constants.SchedulerType.FISHER:
            supplied = kwargs.keys() & {"mu", "smoothness"}
            # Skip the sampling round when the caller supplied both.
            if supplied != {"mu", "smoothness"}:
                mu, smoothness = self._hessian_spectrum(hessian=hessian)
                kwargs.setdefault("mu", mu)
                kwargs.setdefault("smoothness", smoothness)
            # A constant the caller fixed is never overwritten by a refresh.
            if not supplied:
                kwargs["curvature"] = lambda: self._hessian_spectrum(
                    current=True, hessian=hessian
                )

        return target(optimizer, **kwargs)

    def _schedule_horizon(self, hp: base.DelphiConfig, scheduler: str) -> int:
        """Return the step budget the cosine and linear schedules decay over.

        Returns:
            The configured iteration cap, or the epoch cap when only that is
            set.

        Raises:
            ValueError: If neither cap is set, leaving the decay unbounded.
        """
        # Prefer iterations: _schedule_step runs per optimizer step, not per
        # epoch. Either cap may be None, and torch rejects None here.
        horizon = hp.iterations or hp.epochs
        if horizon is None:
            raise ValueError(
                f"{scheduler} needs iterations or epochs "
                "set; it decays over a fixed number of steps."
            )
        return horizon

    def _hessian_spectrum(
        self,
        current: bool = False,
        hessian: Optional[Callable[..., ch.Tensor]] = None,
    ) -> tuple[float, float]:
        """Return the curvature constants FisherLR decays by.

        Args:
            current: Measure at the current iterate rather than at the
                model's default point, its initialization.
            hessian: The Hessian to read; ``self.hessian`` when None.

        Returns:
            Tuple of (mu, smoothness) from this model's Hessian.

        Raises:
            NotImplementedError: If the model cannot supply a Hessian.
            ValueError: If the estimate has no positive curvature.
        """
        if hessian is None and not hasattr(self, "hessian"):
            raise NotImplementedError(
                f"{type(self).__name__} does not implement hessian(), which "
                f"the {constants.SchedulerType.FISHER.value} scheduler needs; "
                "set the scheduler's mu and smoothness explicitly instead."
            )
        if hessian is None:
            # nn.Module.__getattr__ types every attribute as a Tensor.
            hessian = cast(Callable[..., ch.Tensor], getattr(self, "hessian"))  # noqa: B009
        estimate = hessian(getattr(self, "theta").detach()) if current else hessian()  # noqa: B009
        return fisher.FisherLR.spectrum(
            estimate, getattr(self, "independent_coordinates", True)
        )

    def _with_warmup(
        self,
        optimizer: torch.optim.Optimizer,
        options: schedulers_configs.SchedulerOptions,
        base_schedule: torch.optim.lr_scheduler.LRScheduler,
    ) -> torch.optim.lr_scheduler.LRScheduler:
        """Prepend a linear warmup phase to a scheduler when configured.

        Args:
            optimizer: The optimizer the scheduler drives.
            options: The scheduler's section, which sets ``warmup_steps``.
            base_schedule: The scheduler to wrap.

        Returns:
            ``base_schedule`` unchanged, or a SequentialLR that warms up first.
        """
        warmup_steps = options.warmup_steps
        is_plateau = isinstance(
            base_schedule, torch.optim.lr_scheduler.ReduceLROnPlateau
        )
        if warmup_steps <= 0 or is_plateau:
            return base_schedule

        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1e-8,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, base_schedule],
            milestones=[warmup_steps],
        )

    def prepare_owned_updates(
        self, hp: base.DelphiConfig, warm_start: bool = False
    ) -> None:
        """Build the optimizers of a model that drives its own updates.

        The model has them when it overrides ``configure_optimizers`` or its
        config names optimizers; a solver with neither builds none. Called
        by ``Algorithm`` for a model with ``owns_updates``.

        Args:
            hp: Active stage settings.
            warm_start: Whether the run is the warm start.
        """
        overridden = type(self).configure_optimizers is not (
            DelphiModel.configure_optimizers
        )
        if overridden or {"optimizer", "optimizers"} & hp.model_fields_set:
            self.make_optimizer_and_schedule(warm_start=warm_start, hp=hp)

    def training_state(self) -> dict:
        """Return state beyond ``state_dict`` that a resume needs.

        A solver that keeps its iterate in plain attributes returns it here,
        with tensors and numbers only, and takes it back in
        ``load_training_state``.

        Returns:
            The state; empty when the parameters and optimizers hold it all.
        """
        return {}

    def load_training_state(self, state: dict) -> None:  # pylint: disable=unused-argument
        """Restore what ``training_state`` returned.

        Args:
            state: The saved state.
        """

    def _load_checkpoint(self, checkpoint: dict) -> None:
        """Restore weights, optimizers, schedulers and the generator.

        Reads the roles of ``optimizers`` and ``schedulers``. A checkpoint
        from before roles, with a single ``optimizer`` and ``scheduler``,
        restores the ``"main"`` role and warns.

        Args:
            checkpoint: A checkpoint written by ``Trainer.checkpoint_state``.

        Raises:
            ValueError: If the checkpoint's optimizer roles differ from the
                model's.
        """
        keys = constants.CheckpointKey
        if keys.MODEL in checkpoint:
            self.load_state_dict(checkpoint[keys.MODEL])

        optimizers = checkpoint.get(keys.OPTIMIZERS)
        schedulers = checkpoint.get(keys.SCHEDULERS) or {}
        if optimizers is None and (
            checkpoint.get(keys.OPTIMIZER) is not None
            or checkpoint.get(keys.SCHEDULER) is not None
        ):
            warnings.warn(
                "A checkpoint with a single optimizer and scheduler is "
                "deprecated; it restores the 'main' role. Save again to "
                "write every role.",
                DeprecationWarning,
                stacklevel=3,
            )
            optimizers = {optimizers_configs.MAIN_ROLE: checkpoint[keys.OPTIMIZER]}
            schedulers = {optimizers_configs.MAIN_ROLE: checkpoint.get(keys.SCHEDULER)}
        if optimizers is not None:
            if optimizers.keys() != self.optimizers.keys():
                raise ValueError(
                    f"the checkpoint has optimizers {sorted(optimizers)} but "
                    f"the model has {sorted(self.optimizers)}."
                )
            for role, state in optimizers.items():
                if state is not None:
                    self.optimizers[role].load_state_dict(state)
            for role, state in schedulers.items():
                if state is not None and self.schedules.get(role) is not None:
                    self.schedules[role].load_state_dict(state)  # type: ignore[union-attr]

        states = checkpoint.get(keys.RANDOM_STATES) or {}
        if self.generator is not None and constants.GENERATOR_STATE in states:
            self.generator.set_state(states[constants.GENERATOR_STATE])
        if checkpoint.get(keys.TRAINING_STATE):
            self.load_training_state(checkpoint[keys.TRAINING_STATE])

    def validate_before_training(self) -> None:
        """Validate that the model is ready to train.

        Called by gradient descent after ``make_optimizer_and_schedule`` and before
        the training loop begins.  Override this method for models with more
        complex setups (e.g. multi-optimizer models that populate
        ``self.optimizers`` instead of ``self.optimizer``) to perform
        custom readiness checks.

        Raises:
            RuntimeError: If neither ``self.optimizer`` nor ``self.optimizers``
                is set.
        """
        if self.optimizer is None and not self.optimizers:
            raise RuntimeError(
                f"{self} has no optimizer. Ensure make_optimizer_and_schedule "
                "sets self.optimizer or populates self.optimizers."
            )

    def pre_phase_hook(self) -> None:
        """Hook called before each phase, once its run is seeded."""

    def step_pre_hook(
        self, optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict
    ) -> None:  # pylint: disable=unused-argument
        """Hook called when optimizer.step is entered, before it runs.

        On the trainer's standard path the step is ``optimizer.step(closure)``
        and the closure zeroes and recomputes the gradient after this hook,
        so a gradient written here is discarded. Transform gradients with a
        tensor hook (``Tensor.register_hook``), which runs inside backward.
        """

    def step_post_hook(
        self, optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict
    ) -> None:  # pylint: disable=unused-argument
        """Hook called after each optimizer step."""

    def post_epoch_hook(
        self, epoch: int, is_train: bool, loss: Optional[ch.Tensor]
    ) -> None:  # pylint: disable=unused-argument
        """Hook called after each complete pass through the dataset."""

    def post_training_hook(self) -> None:
        """Deprecated: override ``adopt`` instead.

        ``adopt`` calls it, after assigning ``procedure``, when a subclass
        overrides it.
        """

    def adopt(self, procedure: delphi.training.ProcedureResult) -> None:
        """Take the result of a finished fit, before ``on_fit_end`` fires.

        The trainer calls this once after the last phase. The default stores
        the record as ``procedure``; an estimator overrides it to pick the
        reported estimate, calling ``super().adopt(procedure)`` first.
        Parameters set here are those ``on_fit_end`` observes and ``fit``
        returns.

        Args:
            procedure: The record of the whole procedure.
        """
        self.procedure = procedure
        if type(self).post_training_hook is not DelphiModel.post_training_hook:
            warnings.warn(
                "post_training_hook is deprecated; override adopt.",
                DeprecationWarning,
                stacklevel=2,
            )
            self.post_training_hook()

    def _run_trainer(
        self,
        train_loader: Optional[torch.utils.data.DataLoader],
        val_loader: Optional[torch.utils.data.DataLoader],
        *,
        callbacks: Optional[callbacks_module.Callbacks] = None,
        config: Optional[base.DelphiConfig] = None,
        algorithm: Optional[type] = None,
    ) -> delphi.training.ProcedureResult:
        """Build the trainer, run it and adopt the result.

        Args:
            train_loader: Training data, or None for a model with its own.
            val_loader: Validation data, or None.
            callbacks: Observers local to this fit; see ``delphi.callbacks``.
            config: Settings replacing the model's for this fit.
            algorithm: Update class replacing the configured one.

        Returns:
            The record of the procedure, also stored as ``self.procedure``.
        """
        # Imported here: the trainer and the plan import this module.
        # pylint: disable=import-outside-toplevel,redefined-outer-name,reimported
        import delphi.algorithms.plan
        import delphi.trainer

        self.trainer = delphi.trainer.Trainer(
            delphi.algorithms.plan.TrainingPlan(
                self, config=config, algorithm=algorithm
            ),
            callbacks=callbacks,
        )
        return self.trainer.run(train_loader, val_loader)

    def post_warm_start_hook(self, result: delphi.training.RunResult) -> None:  # pylint: disable=unused-argument
        """Hook called with the warm start's record, to adopt its result.

        Args:
            result: The warm-start run.
        """

    def post_phase_hook(
        self, result: delphi.training.RunResult
    ) -> tuple[bool, Optional[str]]:  # pylint: disable=unused-argument
        """Decide whether the procedure stops after a phase, and prepare the next.

        A phase changes the problem, such as a projection budget, and
        training resumes from the current parameters. A model that never
        changes its problem keeps this default and trains in one phase.

        Args:
            result: The phase just finished.

        Returns:
            Tuple of (stop, reason), as ``should_stop``.
        """
        return True, constants.ProcedureStop.SINGLE

    def run_metrics(self) -> dict:
        """Return algorithm-specific facts about the run that just finished.

        Recorded in that run's ``RunResult.metrics``. Defaults to none.
        """
        return {}

    def description(
        self, stage: str, epoch: int, step: int, loss_meter: helpers.AverageMeter
    ) -> str:
        """Return a human-readable tqdm progress string for the current step."""
        return f"[{stage}] Epoch {epoch} | Step {step} | Loss {loss_meter.avg:.4f}"

    def regularize(self, batch: Any) -> ch.Tensor:  # pylint: disable=unused-argument
        """Return the regularization term to add to the loss. Defaults to zero."""
        return ch.tensor(0.0)

    def loss(self, batch: Any, criterion: Optional[Callable] = None) -> ch.Tensor:
        """Evaluate the scalar objective for a training step.

        Args:
            batch: Observations for this step.
            criterion: Bound warm-start loss. None selects the model objective.

        Returns:
            Reduced training loss including regularization.
        """
        return self.compute_loss(batch, criterion).sum() + self.regularize(batch)

    def compute_loss(
        self, batch: Any, criterion: Optional[Callable] = None
    ) -> ch.Tensor:
        """Compute the loss for a single batch.

        Override to implement custom forward and loss logic. The default
        implementation unpacks ``batch`` as ``(inp, targ)`` and evaluates
        the criterion.

        Args:
            batch: A single batch from the DataLoader.
            criterion: The stage's criterion, its parameters bound; by
                default ``self.criterion`` with ``self.criterion_params``.

        Returns:
            Loss tensor (scalar or vector, reduced by the model).
        """
        inp, targ = batch
        pred = self(inp)
        pred_args = pred if isinstance(pred, (tuple, list)) else (pred,)
        if criterion is not None:
            return criterion(*pred_args, targ)
        return self.required_criterion(*pred_args, targ, *self.criterion_params)  # pylint: disable=not-callable

    def compute_val_loss(
        self, batch, criterion: Optional[Callable] = None
    ) -> ch.Tensor:
        """Compute the validation loss for a single batch.

        Defaults to ``compute_loss``. Override to use a different metric
        during validation (e.g. NLL instead of ELBO).

        Args:
            batch: A single batch from the validation DataLoader.
            criterion: As ``compute_loss``.

        Returns:
            Loss tensor (scalar or vector, reduced by the model).
        """
        return self.compute_loss(batch, criterion)

    def decrement_tolerance(self) -> float:
        """Return the problem's scale for a squared decrement test.

        Raises:
            InvalidArgumentValueError: If neither the config nor the model
                provides a tolerance for this criterion.
        """
        raise errors.InvalidArgumentValueError(
            "Set the Newton option tolerance or supply decrement_tolerance() on the model."
        )

    def prepare_batch(self, batch: Any) -> None:
        """Prepare model state once before any closure evaluations.

        Args:
            batch: Observations for the upcoming training step.
        """

    def train_batch(self, batch: object) -> delphi.training.StepResult:
        """Execute a model-owned solver update.

        Args:
            batch: Current observations or None for a self-contained solver.

        Returns:
            The update record consumed by the trainer.

        Raises:
            NotImplementedError: If the solver supplies no update.
        """
        raise NotImplementedError("A model owning its updates must define train_batch.")

    def evaluate(self) -> dict:
        """Compute validation metrics without a DataLoader.

        Called by the trainer when no val_loader is provided. Return a
        dict with at least ``"loss"`` to enable early stopping and
        best-model tracking. The default returns an empty dict.

        Returns:
            Metrics dict, e.g. ``{"loss": tensor, "reward": float}``.
        """
        return {}

    def should_stop(self) -> tuple[bool, Optional[ModelStopReason]]:
        """Return a problem-specific completion signal for the algorithm.

        Returns:
            Whether the model's own criterion fired and its optional explanation.
        """
        return False, None

    def batch_metrics(self) -> dict:
        """Return per-batch metrics for the trainer to track.

        Called by the trainer after each train and val step. Return a dict
        of metric names to scalar values; the trainer accumulates running
        averages across the epoch. Override for classification accuracy,
        reward signals, ELBO components, etc.

        Returns:
            Dict mapping metric names to scalar or float values.
        """
        return {}

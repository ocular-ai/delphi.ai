# Author: pstefanou12@
"""Parent class for models to train in the delphi trainer."""

from collections.abc import Callable
import inspect
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Optional, cast
import warnings

import pydantic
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

# Each torch class paired with the config section whose aliases name its
# keyword arguments.
OPTIMIZER_SECTIONS: dict[str, tuple[type, type[pydantic.BaseModel]]] = {
    constants.OptimizerType.SGD: (torch.optim.SGD, optimizers_configs.SGDConfig),
    constants.OptimizerType.ADAM: (torch.optim.Adam, optimizers_configs.AdamConfig),
    constants.OptimizerType.ADAMW: (torch.optim.AdamW, optimizers_configs.AdamConfig),
    constants.OptimizerType.LBFGS: (torch.optim.LBFGS, optimizers_configs.LBFGSConfig),
    constants.OptimizerType.NEWTON: (newton.Newton, optimizers_configs.NewtonConfig),
}
SCHEDULER_SECTIONS: dict[
    constants.SchedulerType, tuple[type, type[pydantic.BaseModel]]
] = {
    constants.SchedulerType.STEP: (
        torch.optim.lr_scheduler.StepLR,
        schedulers_configs.StepLRConfig,
    ),
    constants.SchedulerType.MULTI_STEP: (
        torch.optim.lr_scheduler.MultiStepLR,
        schedulers_configs.MultiStepLRConfig,
    ),
    constants.SchedulerType.EXPONENTIAL: (
        torch.optim.lr_scheduler.ExponentialLR,
        schedulers_configs.ExponentialLRConfig,
    ),
    constants.SchedulerType.COSINE: (
        torch.optim.lr_scheduler.CosineAnnealingLR,
        schedulers_configs.CosineLRConfig,
    ),
    constants.SchedulerType.LINEAR: (
        torch.optim.lr_scheduler.LinearLR,
        schedulers_configs.LinearLRConfig,
    ),
    constants.SchedulerType.CYCLIC: (
        torch.optim.lr_scheduler.CyclicLR,
        schedulers_configs.CyclicLRConfig,
    ),
    constants.SchedulerType.REDUCE_ON_PLATEAU: (
        torch.optim.lr_scheduler.ReduceLROnPlateau,
        schedulers_configs.PlateauLRConfig,
    ),
    constants.SchedulerType.INVERSE_TIME: (
        inverse_time.InverseTimeLR,
        schedulers_configs.InverseTimeLRConfig,
    ),
    constants.SchedulerType.FISHER: (
        fisher.FisherLR,
        schedulers_configs.FisherLRConfig,
    ),
}


class DelphiModel(ch.nn.Module, Generic[base.ConfigT]):  # pylint: disable=too-many-instance-attributes,abstract-method
    """Parent/abstract class for models to be passed into the trainer.

    Concrete subclasses must define a ``defaults`` class attribute pointing to
    their Pydantic config class::

        class MyModel(DelphiModel[MyConfig]):
            defaults = MyConfig

    Subclasses may also register custom optimizers via the class-level registry::

        DelphiModel.register_optimizer("adamw", lambda m, p: AdamW(p, lr=m.hyperparameters.lr))

    A factory registered on ``DelphiModel`` is available to every model; one
    registered on a subclass applies only to that subclass and its children.
    Algorithms needing several optimizers at once, such as a GAN, should
    instead override ``make_optimizer_and_schedule`` to populate
    ``self.optimizers`` and drive the updates from ``train_batch``.
    """

    _OPTIMIZER_REGISTRY: ClassVar[dict[str, Callable]] = {}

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

        self.criterion: Optional[Callable] = None
        self.criterion_params: list = []
        # The objective of the warm start, which runs only when the config
        # sets a warm-start budget: a criterion with its parameters bound.
        self.warm_start_criterion: Optional[Callable] = None
        # The warm-start criterion's Hessian, which the fisher scheduler needs
        # during the stage; ``hessian`` belongs to the main criterion.
        self.warm_start_hessian: Optional[Callable[..., ch.Tensor]] = None
        self.model: Optional[ch.nn.Module] = None
        # Additional optimizer slots for multi-optimizer algorithms (GANs, etc.).
        self.optimizers: dict[str, torch.optim.Optimizer] = {}
        self.procedure: Optional[delphi.training.ProcedureResult] = None
        self.trainer: Optional[delphi.trainer.Trainer] = None

    @property
    def dtype(self) -> ch.dtype:
        """The floating dtype the config's ``dtype`` names."""
        return getattr(ch, self.hyperparameters.dtype)

    @property
    def converged_(self) -> bool:
        """Whether the last fit stopped on a criterion rather than its budget."""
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

    def make_optimizer_and_schedule(
        self,
        checkpoint: Optional[dict] = None,
        warm_start: bool = False,
        *,
        hp: Optional[base.DelphiConfig] = None,
    ) -> tuple[torch.optim.Optimizer, Optional[torch.optim.lr_scheduler.LRScheduler]]:
        """Create and store the optimizer and learning-rate scheduler.

        Parameter groups are sourced from ``parameter_groups()``.  Override
        that method to assign different hyperparameters to different parameter
        subsets.

        Args:
            checkpoint: Optional dict containing optimizer/scheduler state to restore.
            hp: Active stage settings. Direct calls use the estimator defaults.
            warm_start: Whether the run is the warm start, which trains
                ``warm_start_criterion`` instead of the model's own.

        Returns:
            Tuple of (optimizer, scheduler).
        """
        if hp is None:
            hp = self.hyperparameters
        if (
            warm_start
            and self.warm_start_hessian is None
            and self._get_scheduler_type(hp) is constants.SchedulerType.FISHER
        ):
            raise ValueError(
                f"{self} warm-starts under the fisher scheduler but has no "
                "warm_start_hessian; its hessian belongs to the main criterion."
            )
        groups = self.parameter_groups()

        self.optimizer = self._create_optimizer(hp, groups, warm_start)
        self.optimizer.register_step_pre_hook(self.step_pre_hook)
        self.optimizer.register_step_post_hook(self.step_post_hook)

        self.schedule = self._create_scheduler(
            hp, self._choose_schedule_hessian(warm_start)
        )

        if checkpoint:
            self._load_checkpoint(checkpoint)

        return self.optimizer, self.schedule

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
    def register_optimizer(cls, name: str, factory: Callable) -> None:
        """Register a custom optimizer factory under the given name.

        Args:
            name: Lowercase optimizer name (e.g. ``"adamw"``).
            factory: Callable with signature ``(model, params) -> Optimizer``
                where ``model`` is the ``DelphiModel`` instance and ``params``
                is the iterable of parameters to optimize.
        """
        # Write into this class's own registry, creating it on first use, so
        # the entry does not leak to sibling classes or up to the base.
        if "_OPTIMIZER_REGISTRY" not in cls.__dict__:
            cls._OPTIMIZER_REGISTRY = {}
        cls._OPTIMIZER_REGISTRY[name.lower()] = factory

    def _registered_factory(self, name: str) -> Optional[Callable]:
        """Return the factory registered for name, searching base classes.

        Resolving along the MRO rather than copying at class-definition time
        means a factory registered on ``DelphiModel`` reaches models defined before
        the registration -- the usual case in a notebook -- while a factory
        registered on one model stays with it.

        Args:
            name: Lowercase optimizer name.

        Returns:
            The factory, or None if no class in the MRO registered one.
        """
        for klass in type(self).__mro__:
            registry = klass.__dict__.get("_OPTIMIZER_REGISTRY")
            if registry and name in registry:
                return registry[name]
        return None

    def _create_optimizer(
        self, hp: base.DelphiConfig, params: list[dict], warm_start: bool = False
    ) -> torch.optim.Optimizer:
        """Create and return the configured optimizer.

        A factory registered via ``register_optimizer`` takes precedence, so a
        built-in name can be replaced; otherwise the optimizer is built from
        its entry in ``OPTIMIZER_SECTIONS``, or for ``newton`` from the
        model's curvature, ``hessian(theta)``.

        Args:
            params: Parameter groups to optimize.
            warm_start: Whether the run is the warm start, whose Hessian is
                ``warm_start_hessian``.

        Returns:
            The constructed optimizer.

        Raises:
            ValueError: If the configured name is neither registered nor
                built in.
        """
        optimizer_type = hp.optimizer.lower()

        factory = self._registered_factory(optimizer_type)
        if factory is not None:
            return factory(self, params)

        if optimizer_type == constants.OptimizerType.NEWTON:
            hessian = self._model_method(
                "warm_start_hessian" if warm_start else "hessian"
            )
            return newton.Newton(
                params, hessian, **self._kwargs_for(hp, optimizers_configs.NewtonConfig)
            )

        if optimizer_type in OPTIMIZER_SECTIONS:
            target, section = OPTIMIZER_SECTIONS[optimizer_type]
            kwargs = self._shared_optimizer_kwargs(hp, target)
            kwargs.update(self._kwargs_for(hp, section))
            return target(params, **kwargs)

        raise ValueError(f"Unsupported optimizer: {optimizer_type}")

    def _model_method(self, name: str) -> Callable:
        """Return the model's method name, which an optimizer needs.

        Newton needs ``hessian`` (``warm_start_hessian`` in the warm start)
        and, unless ``newton_tolerance`` is set, ``decrement_tolerance``.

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
        """Return the lowercase optimizer type string from hyperparameters."""
        return self.hyperparameters.optimizer.lower()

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

    def _kwargs_for(
        self, hp: base.DelphiConfig, section: type[pydantic.BaseModel]
    ) -> dict:
        """Return the torch keyword arguments a config section declares.

        Each section's fields carry ``serialization_alias`` set to torch's own
        parameter name, so dumping by alias yields the keyword arguments
        directly. Fields left as None are dropped so torch applies its own
        default, and fields without an alias are read by the model instead.

        Args:
            section: The config section whose fields to collect.

        Returns:
            Keyword arguments for the torch class that section describes.
        """
        return hp.model_dump(
            by_alias=True,
            include={
                name
                for name, field in section.model_fields.items()
                if field.serialization_alias
            },
            exclude_none=True,
        )

    def _shared_optimizer_kwargs(self, hp: base.DelphiConfig, target: type) -> dict:
        """Return the unprefixed optimizer arguments ``target`` accepts.

        ``lr`` and friends are declared on OptimizerConfig rather than on a
        per-optimizer section because they apply to whichever optimizer is
        selected, so they are filtered by what the target actually takes.

        Args:
            target: The torch optimizer class.

        Returns:
            The subset of shared arguments in the target's signature.
        """
        shared = {
            "lr": hp.lr,
            "weight_decay": hp.weight_decay,
            "maximize": hp.maximize,
            "foreach": hp.foreach,
            "differentiable": hp.differentiable,
            "fused": hp.fused,
        }
        accepted = inspect.signature(target).parameters
        return {k: v for k, v in shared.items() if k in accepted and v is not None}

    def _create_scheduler(
        self, hp: base.DelphiConfig, hessian: Optional[Callable[..., ch.Tensor]] = None
    ) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
        """Create and return the configured learning-rate scheduler, or None.

        Args:
            hessian: The Hessian to read; ``self.hessian`` when None.
        """
        if hp.constant:
            return None

        scheduler_type = self._get_scheduler_type(hp)
        if not scheduler_type:
            return None

        if scheduler_type not in SCHEDULER_SECTIONS:
            raise ValueError(f"Unsupported scheduler: {scheduler_type}")

        base_schedule = self._build_scheduler(hp, scheduler_type, hessian)
        return self._with_warmup(hp, base_schedule)

    def _build_scheduler(
        self,
        hp: base.DelphiConfig,
        scheduler_type: constants.SchedulerType,
        hessian: Optional[Callable[..., ch.Tensor]] = None,
    ):
        """Build a scheduler from its config section.

        Args:
            scheduler_type: Key into ``SCHEDULER_SECTIONS``.
            hessian: The Hessian to read; ``self.hessian`` when None.

        Returns:
            The constructed scheduler.
        """
        target, section = SCHEDULER_SECTIONS[scheduler_type]
        kwargs = self._kwargs_for(hp, section)

        # These cannot come from a section: the horizon is the trainer's, and
        # CyclicLR's max_lr is only known once the optimizer exists.
        if scheduler_type is constants.SchedulerType.COSINE:
            kwargs["T_max"] = self._schedule_horizon(hp)
        elif scheduler_type is constants.SchedulerType.LINEAR:
            kwargs["total_iters"] = self._schedule_horizon(hp)
        elif scheduler_type is constants.SchedulerType.CYCLIC:
            kwargs.setdefault("max_lr", self.required_optimizer.param_groups[0]["lr"])
            kwargs["cycle_momentum"] = False
        elif scheduler_type is constants.SchedulerType.FISHER:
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

        return target(self.required_optimizer, **kwargs)

    def _schedule_horizon(self, hp: base.DelphiConfig) -> int:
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
                f"{hp.scheduler} needs iterations or epochs "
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
                "set fisher_mu and fisher_smoothness explicitly instead."
            )
        if hessian is None:
            # nn.Module.__getattr__ types every attribute as a Tensor.
            hessian = cast(Callable[..., ch.Tensor], getattr(self, "hessian"))  # noqa: B009
        estimate = hessian(getattr(self, "theta").detach()) if current else hessian()  # noqa: B009
        return fisher.FisherLR.spectrum(
            estimate, getattr(self, "independent_coordinates", True)
        )

    def _with_warmup(
        self, hp: base.DelphiConfig, base_schedule: torch.optim.lr_scheduler.LRScheduler
    ) -> torch.optim.lr_scheduler.LRScheduler:
        """Prepend a linear warmup phase to a scheduler when configured.

        Args:
            base_schedule: The scheduler to wrap.

        Returns:
            ``base_schedule`` unchanged, or a SequentialLR that warms up first.
        """
        warmup_steps = hp.warmup_steps
        is_plateau = isinstance(
            base_schedule, torch.optim.lr_scheduler.ReduceLROnPlateau
        )
        if warmup_steps <= 0 or is_plateau:
            return base_schedule

        warmup = torch.optim.lr_scheduler.LinearLR(
            self.required_optimizer,
            start_factor=1e-8,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            self.required_optimizer,
            schedulers=[warmup, base_schedule],
            milestones=[warmup_steps],
        )

    def _get_scheduler_type(
        self, hp: base.DelphiConfig
    ) -> Optional[constants.SchedulerType]:
        """Return the configured scheduler type, or None when none is set.

        Returns:
            The scheduler type, or None.

        Raises:
            ValueError: If the configured name is not a known scheduler.
        """
        scheduler = hp.scheduler
        if not scheduler:
            return None
        try:
            return constants.SchedulerType(str(scheduler).lower())
        except ValueError:
            raise ValueError(f"Unsupported scheduler: {scheduler}") from None

    def _load_checkpoint(self, checkpoint: dict) -> None:
        """Restore the weights, optimizer, scheduler and generator from checkpoint."""
        if constants.CheckpointKey.MODEL in checkpoint:
            self.load_state_dict(checkpoint[constants.CheckpointKey.MODEL])

        if (
            constants.CheckpointKey.OPTIMIZER in checkpoint
            and self.optimizer is not None
        ):
            self.optimizer.load_state_dict(
                checkpoint[constants.CheckpointKey.OPTIMIZER]
            )

        if (
            constants.CheckpointKey.SCHEDULER in checkpoint
            and self.schedule is not None
        ):
            self.schedule.load_state_dict(checkpoint[constants.CheckpointKey.SCHEDULER])

        states = checkpoint.get(constants.CheckpointKey.RANDOM_STATES) or {}
        if self.generator is not None and constants.GENERATOR_STATE in states:
            self.generator.set_state(states[constants.GENERATOR_STATE])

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
            "Set newton_tolerance or supply decrement_tolerance() on the model."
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

# Author: pstefanou12@
"""Module used for training models."""

from collections.abc import Iterable, Mapping
import copy
import dataclasses
import itertools
import logging
import os
from time import perf_counter, time
from typing import Optional, Union
import warnings

from cox.store import Store
import torch as ch
import torch.optim.lr_scheduler
import torch.utils.data

from delphi import callbacks as callbacks_module
from delphi import delphi
from delphi import training as training_lib
from delphi.algorithms import base as algorithms
from delphi.algorithms import convergence
from delphi.algorithms import convergence as criteria
from delphi.algorithms import phases as phases_lib
from delphi.algorithms import plan as plan_lib
from delphi.base import errors
from delphi.sampling import rng
from delphi.utils import constants, helpers

# Keep the existing public result types available from delphi.trainer.
RunResult = training_lib.RunResult
ProcedureResult = training_lib.ProcedureResult
Stage = training_lib.Stage


# The run's state a checkpoint carries so a resumed run's record matches an
# uninterrupted one.
_PROGRESS_FIELDS = (
    "train_losses",
    "val_losses",
    "epoch_train_losses",
    "epoch_val_losses",
    "param_history",
    "val_param_history_indices",
    "grad_norms",
    "_update_times",
    "_ema_sum",
    "_ema_steps",
    "_best_index",
    "_best_params",
    "_final_params",
    "_updates",
    "_role_updates",
    "convergence",
)


class _Hooks:
    """The handles of the hooks a stage installs, removed together."""

    def __init__(self, handles: list):
        self._handles = handles

    def remove(self) -> None:
        """Remove every hook."""
        for handle in self._handles:
            handle.remove()


class Trainer:  # pylint: disable=too-many-instance-attributes
    """Trainer class for fitting delphi models using iterative optimization."""

    def __init__(
        self,
        plan: plan_lib.TrainingPlan,
        *,
        store: Optional[Store] = None,
        callbacks: Optional[callbacks_module.Callbacks] = None,
    ):
        """Bind a resolved procedure, an optional store and callbacks.

        Prefer ``Trainer.fit``, which builds the plan itself.

        Args:
            plan: Validated model, algorithm selection and stage settings.
            store: Optional experiment log, logged to as the ``store``
                built-in callback does.
            callbacks: Observers for this trainer's runs; see
                ``delphi.callbacks``. They follow those the config names.
        """
        if not isinstance(plan, plan_lib.TrainingPlan):
            raise errors.InvalidArgumentValueError("Trainer requires a TrainingPlan.")
        self.plan = plan
        self.model = plan.model
        self.settings = training_lib.RunSettings.from_config(plan.main)
        self._algorithm: Optional[algorithms.Algorithm] = None
        self.logger: logging.Logger = logging.getLogger(__name__)
        self._store: Optional[Store] = store
        self._callbacks = callbacks
        self._handlers: callbacks_module.Handlers = {}

        self._stage: Optional[Stage] = None
        self.result: Optional[RunResult] = None
        self.procedure: Optional[ProcedureResult] = None
        self.phase_policy: phases_lib.PhasePolicy = plan.phase_policy()
        # The procedure around the running stage, which a checkpoint adds.
        self._warm_run: Optional[RunResult] = None
        self._warm_model: Optional[dict] = None
        self._completed: list[RunResult] = []
        self._stage_start: Optional[dict] = None
        self._reset_run_state()

    @classmethod
    def fit(  # pylint: disable=too-many-arguments
        cls,
        model: delphi.DelphiModel,
        train_loader: Optional[torch.utils.data.DataLoader],
        val_loader: Optional[torch.utils.data.DataLoader],
        *,
        callbacks: Optional[callbacks_module.Callbacks] = None,
        config=None,
        algorithm: Optional[type[algorithms.Algorithm]] = None,
        checkpoint: Optional[dict] = None,
        adopt: bool = True,
    ) -> ProcedureResult:
        """Train a model: an optional warm start, then phases until done.

        Builds the ``TrainingPlan`` from the model's config, runs it, has
        the model adopt the result, then fires ``on_fit_end``. See ``run``.

        Args:
            model: The model to train.
            train_loader: Training data, or ``None`` for a model that
                generates its own.
            val_loader: Validation data, or ``None``.
            callbacks: Observers local to this fit, after those the config
                names: a mapping from event name to functions, or a sequence
                of objects with some ``on_*`` methods.
            config: Settings replacing the model's, for a nested fit or a
                refinement.
            algorithm: Update class replacing the configured one.
            checkpoint: Checkpoint to resume the procedure from.
            adopt: Whether ``model.adopt`` takes the result. Pass False for
                a nested solve whose record the caller reads itself.

        Returns:
            The record of the procedure.

        Raises:
            InvalidArgumentValueError: For an unknown callback event.
            ValueError: As ``run``.
        """
        trainer = cls(
            plan_lib.TrainingPlan(model, config=config, algorithm=algorithm),
            callbacks=callbacks,
        )
        return trainer.run(train_loader, val_loader, checkpoint=checkpoint, adopt=adopt)

    @property
    def algorithm(self) -> algorithms.Algorithm:
        """Return the current stage's procedure.

        Raises:
            InvalidArgumentValueError: If training has not begun.
        """
        if self._algorithm is None:
            raise errors.InvalidArgumentValueError(
                "Start a training stage before requesting an algorithm."
            )
        return self._algorithm

    def _reset_run_state(self) -> None:
        """Clear the state of one run, so the trainer can run again.

        A finished run keeps its histories, so a warm start or a further
        phase needs this first.
        """
        self.epoch: int = 0
        self.iterations: int = 0
        # Store procedure history in lists to avoid torch.cat overhead.
        self.train_losses: list[ch.Tensor] = []
        self.val_losses: list[ch.Tensor] = []
        # Epoch-level averages for loss_tol and patience stop criteria.
        self.epoch_train_losses: list[float] = []
        self.epoch_val_losses: list[float] = []
        self.param_history: list[ch.Tensor] = []
        self.val_param_history_indices: list[int] = []
        self.grad_norms: list[float] = []
        # The histories above as tensors, set when a run finishes.
        self.stacked_train_losses: ch.Tensor = ch.tensor([])
        self.stacked_val_losses: ch.Tensor = ch.tensor([])
        self.stacked_param_history: ch.Tensor = ch.empty(0)
        self.stacked_grad_norms: ch.Tensor = ch.tensor([])
        # Zero-initialized and bias-corrected on read, so the starting
        # point carries no more weight than any other step.
        self._ema_sum: Optional[ch.Tensor] = None
        self._ema_steps: int = 0

        self.num_batches: Optional[int] = None
        self._role_updates: dict[str, int] = {}
        self._hooked = False
        self._update_times: list[float] = []
        self._commit_started: Optional[float] = None
        # Training batches taken in the epoch under way, which a resume skips.
        self._epoch_batches = 0
        self._skip_batches = 0
        # The training epoch's running means, which a mid-epoch resume restores.
        self._train_loss = helpers.AverageMeter()
        self._train_meters: dict[str, helpers.AverageMeter] = {}
        # A periodic checkpoint waiting for an accumulated update to finish.
        self._checkpoint_due = False
        self._epoch_rng: Optional[dict[str, object]] = None
        self._resume_rng: Optional[tuple[dict, dict]] = None
        self._in_epoch = False
        self._in_step = False

        self.t_start: float = 0.0
        self.t_end: Optional[float] = None
        self.procedure_duration: Optional[float] = None
        self._best_index: Optional[int] = None
        # Kept apart from the sampled param_history so its cadence cannot
        # replace either iterate with an earlier one.
        self._best_params: Optional[ch.Tensor] = None
        self._final_params: Optional[ch.Tensor] = None
        # Either a state_dict (in-memory) or a filesystem path (disk) to the
        # best checkpoint; None when neither saving mode is active.
        self._best_model_state: Optional[Union[dict, str]] = None
        self.limit: Optional[training_lib.Limit] = None
        self.convergence: Optional[criteria.Convergence] = None
        # Size of the training dataset; set by train_model for ELBO scaling etc.
        self.dataset_size: Optional[int] = None

        self._updates: dict[str, int] = {}
        self._last_step = training_lib.StepResult()
        # Most recent global gradient L2 norm; set every step regardless of
        # record_params_every so it is always available for logging.
        self._last_grad_norm: Optional[float] = None

    def train_model(
        self,
        train_loader: Optional[torch.utils.data.DataLoader],
        val_loader: Optional[torch.utils.data.DataLoader],
        store: Optional[Store] = None,
        checkpoint: Optional[dict] = None,
    ) -> ProcedureResult:
        """Deprecated: use ``Trainer.fit`` or ``run``.

        Args:
            train_loader: DataLoader for the training set, or ``None``.
            val_loader: DataLoader for the validation set, or ``None``.
            store: Optional cox store for logging epoch metrics.
            checkpoint: Optional checkpoint dict to resume from, in the
                warm start or the phase it was saved in.

        Returns:
            The record of the procedure.
        """
        warnings.warn(
            "Trainer.train_model is deprecated; use Trainer.fit.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.run(train_loader, val_loader, store=store, checkpoint=checkpoint)

    def run(  # pylint: disable=too-many-arguments
        self,
        train_loader: Optional[torch.utils.data.DataLoader],
        val_loader: Optional[torch.utils.data.DataLoader],
        *,
        store: Optional[Store] = None,
        checkpoint: Optional[dict] = None,
        adopt: bool = True,
    ) -> ProcedureResult:
        """Train the model: an optional warm start, then phases until done.

        A config with a warm-start budget runs the model's warm-start
        criterion first. Each phase then trains the model's own criterion from
        the current parameters until ``algorithm.post_phase_hook`` stops them or
        ``max_phases`` caps them. A model that never changes its problem keeps
        the default hook and trains once.

        Pass ``train_loader=None`` for environment-driven algorithms (RL,
        online EM) where the model's ``train_batch(None)`` generates data
        internally. Pass ``val_loader=None`` to use ``model.evaluate()``
        for validation.

        The procedure draws from ``model.generator`` and leaves torch's global
        RNG as it found it; without a generator it draws from the global RNG.

        Events fire as listed in ``delphi.callbacks``. A callback that raises
        aborts the run: ``on_exception`` fires and the error propagates.

        Args:
            train_loader: DataLoader for the training set, or ``None``.
            val_loader: DataLoader for the validation set, or ``None``.
            store: Optional cox store for logging epoch metrics.
            checkpoint: Optional checkpoint dict to resume from, in the
                warm start or the phase it was saved in.
            adopt: Whether ``model.adopt`` takes the result before
                ``on_fit_end``.

        Returns:
            The record of the procedure.

        Raises:
            InvalidArgumentValueError: For an unknown callback event.
            ValueError: If train_loader has no samples (mapped datasets only),
                or the checkpoint does not fit this procedure.
        """
        if train_loader is not None:
            try:
                if len(train_loader.dataset) == 0:  # type: ignore[arg-type]
                    raise ValueError("No datapoints in train loader.")
            except TypeError:
                pass  # IterableDataset does not support len().
        self._handlers = self._build_handlers(store or self._store)

        try:
            self._emit("on_fit_start", callbacks_module.FitStartEvent(self.plan.main))
            procedure = self._run_procedure(train_loader, val_loader, checkpoint)
            if adopt:
                self.model.adopt(procedure)
            self._emit("on_fit_end", procedure)
        except BaseException as error:
            self._emit_exception(error)
            raise
        return procedure

    def _run_procedure(
        self,
        train_loader: Optional[torch.utils.data.DataLoader],
        val_loader: Optional[torch.utils.data.DataLoader],
        checkpoint: Optional[dict],
    ) -> ProcedureResult:
        """Run the warm start and the phases, and return their record."""
        started = time()
        # Criteria drawing from torch.distributions cannot take a generator.
        with rng.fork(self.model.generator):
            warm_start = self._run_warm_start(train_loader, val_loader, checkpoint)
            if checkpoint and _saved_in_warm_start(checkpoint):
                checkpoint = None
            phases, reason, met, limit = self._train_phases(
                train_loader, val_loader, checkpoint
            )
        self.procedure = ProcedureResult(
            warm_start=warm_start,
            phases=phases,
            converged=(
                met.converged
                if met is not None
                else reason != constants.ProcedureStop.RADIUS_LIMIT
                and self.algorithm.converged(phases[-1], reason)
            ),
            stop_reason=reason,
            phase_convergence=met,
            limit=limit,
            seconds=time() - started,
        )
        self.logger.info(f"stopped after {len(phases)} phase(s): {reason}")
        return self.procedure

    def _run_warm_start(
        self,
        train_loader: Optional[torch.utils.data.DataLoader],
        val_loader: Optional[torch.utils.data.DataLoader],
        checkpoint: Optional[dict],
    ) -> Optional[RunResult]:
        """Run the planned warm start, or take its record from a checkpoint.

        Raises:
            ValueError: If the checkpoint lacks the planned warm start.
        """
        stage = self.plan.warm_start
        self._warm_run = None
        self._completed = []
        if stage is None:
            return None
        if checkpoint is None or _saved_in_warm_start(checkpoint):
            stage = dataclasses.replace(stage, checkpoint=checkpoint)
            run = self._run_stage(stage, train_loader, val_loader)
        else:
            keys = constants.CheckpointKey
            if checkpoint.get(keys.WARM_START) is None:
                raise ValueError(
                    "the checkpoint has no warm start, which this procedure begins with."
                )
            run = RunResult(config=stage.config, **checkpoint[keys.WARM_START])
            # The hook reads the weights the warm start ended at.
            self.model.load_state_dict(checkpoint[keys.WARM_START_MODEL])
        self._warm_run = run
        self._warm_model = copy.deepcopy(self.model.state_dict())
        self.model.post_warm_start_hook(run)
        return run

    def _resume_phases(
        self, checkpoint: Optional[dict], policy: phases_lib.PhasePolicy
    ) -> list[RunResult]:
        """Return a checkpoint's finished phases, and restore the policy."""
        if not checkpoint:
            return []
        keys = constants.CheckpointKey
        phases = [
            RunResult(config=self.plan.main.model_copy(), **record)
            for record in checkpoint.get(keys.COMPLETED, ())
        ]
        if phases:
            policy.load_state_dict(checkpoint[keys.POLICY], phases[-1])
        return phases

    def _build_handlers(self, store: Optional[Store]) -> callbacks_module.Handlers:
        """Resolve the callbacks: config-named, the store, then local ones."""
        named = list(self.plan.main.callbacks)
        names = [e if isinstance(e, str) else e.get("name") for e in named]
        if self.plan.main.tqdm and "progress" not in names:
            named.insert(0, "progress")
        handlers: callbacks_module.Handlers = {}
        callbacks_module.add_callbacks(handlers, callbacks_module.resolve_named(named))
        if store is not None:
            callbacks_module.add_callbacks(
                handlers, [callbacks_module.StoreCallback(store=store)]
            )
        callbacks_module.add_callbacks(handlers, self._callbacks)
        return handlers

    def _emit(self, name: str, event: object) -> None:
        """Pass an event to its callbacks, if any."""
        for function in self._handlers.get(name, ()):
            function(self, self.model, event)

    def _emit_exception(self, error: BaseException) -> None:
        """Report a failure without letting a callback replace it."""
        event = callbacks_module.ExceptionEvent(error)
        for function in self._handlers.get("on_exception", ()):
            try:
                function(self, self.model, event)
            except Exception:  # pylint: disable=broad-exception-caught
                self.logger.exception("on_exception callback failed")

    def seconds_elapsed(self) -> float:
        """Return the seconds since the current run began."""
        return time() - self.t_start

    def _count_update(self, role: str) -> int:
        """Count one committed update of a role and return its 1-based index."""
        index = self._role_updates.get(role, 0) + 1
        self._role_updates[role] = index
        return index

    def _emit_update(
        self, role: str, metrics: Optional[Mapping[str, float]] = None
    ) -> None:
        """Count one committed update of a role and pass it to ``on_update``.

        Args:
            role: The optimizer's role, or the counted name of a solver.
            metrics: The step's metrics; None reads the model's own.
        """
        index = self._count_update(role)
        handlers = self._handlers.get("on_update", ())
        if not handlers:
            return
        if metrics is None:
            metrics = self.model.batch_metrics()
        event = callbacks_module.UpdateEvent(role, index, self.iterations + 1, metrics)
        for function in handlers:
            function(self, self.model, event)

    def _watch_updates(self) -> Optional[_Hooks]:
        """Follow each optimizer's steps: emit its update, then advance its schedule.

        A hook runs only when its optimizer actually steps, so a skipped
        update, such as a scaler's overflow, advances nothing. The hook of a
        role counts and emits that role's updates, and then steps its
        scheduler; a metric-based scheduler waits for validation instead.

        Returns:
            The hooks' handle, or None when the stage has no optimizer, whose
            updates ``train_step`` then counts from the step result.
        """
        self._hooked = False
        optimizers = self.model.optimizers
        if not optimizers or not (
            self.model.owns_updates or hasattr(self._algorithm, "optimizer")
        ):
            return None
        self._hooked = True

        def watch(role: str, optimizer: ch.optim.Optimizer):
            def after_step(_optimizer, _args, _kwargs) -> None:
                self._emit_update(role)
                schedule = self.model.schedules.get(role)
                if schedule is not None and not isinstance(
                    schedule, ch.optim.lr_scheduler.ReduceLROnPlateau
                ):
                    schedule.step()

            return optimizer.register_step_post_hook(after_step)

        return _Hooks(
            [watch(role, optimizer) for role, optimizer in optimizers.items()]
        )

    def _train_phases(
        self,
        train_loader: Optional[torch.utils.data.DataLoader],
        val_loader: Optional[torch.utils.data.DataLoader],
        checkpoint: Optional[dict],
    ) -> tuple[
        tuple[RunResult, ...],
        str,
        Optional[convergence.Convergence],
        Optional[training_lib.Limit],
    ]:
        """Run phases until the policy settles or ``max_phases`` caps them.

        Every finished phase is evaluated, including the last one a cap
        allows. The policy changes the problem only if another phase follows.

        Returns:
            The phases' records in order, why no further phase ran, the
            criterion the last phase met, if any, and ``Limit.PHASES`` when
            ``max_phases`` ended them.
        """
        policy = self.phase_policy = self.plan.phase_policy()
        phases = self._completed = self._resume_phases(checkpoint, policy)
        while True:
            stage = Stage(
                phase=len(phases) + 1,
                config=self.plan.main.model_copy(),
                previous=phases[-1] if phases else None,
                checkpoint=checkpoint,
            )
            run = self._run_stage(stage, train_loader, val_loader)
            phases.append(run)
            checkpoint = None
            met = policy.evaluate(run)
            reason = self._phase_stop(policy, run, met)
            cap = self.settings.max_phases
            capped = cap is not None and len(phases) >= cap
            if reason is None and capped:
                reason = constants.ProcedureStop.PHASE_LIMIT
            if reason is not None:
                limit = training_lib.Limit.PHASES if capped else None
                return tuple(phases), reason, met, limit
            policy.prepare_next()

    def _phase_stop(
        self,
        policy: phases_lib.PhasePolicy,
        run: RunResult,
        met: Optional[convergence.Convergence],
    ) -> Optional[str]:
        """Return why the procedure ends after this phase, or None.

        A model that overrides ``post_phase_hook`` decides for itself.
        """
        model_stop, model_reason = self.model.post_phase_hook(run)
        if met is not None:
            return str(met.criterion)
        overridden = (
            type(self.model).post_phase_hook is not delphi.DelphiModel.post_phase_hook
        )
        if overridden:
            return model_reason if model_stop else None
        return policy.settled(run)

    def _run_stage(
        self,
        stage: Stage,
        train_loader: Optional[torch.utils.data.DataLoader],
        val_loader: Optional[torch.utils.data.DataLoader],
    ) -> RunResult:
        """Run a stage without changing the model's estimator config."""
        self._reset_run_state()
        self._stage = stage
        self.settings = training_lib.RunSettings.from_config(stage.config)
        handle = None
        try:
            self._emit("on_phase_start", callbacks_module.PhaseStartEvent(stage))
            self.model.to(self.settings.device)
            self._mark_stage_start(stage.checkpoint)
            if not stage.warm_start:
                self.model.pre_phase_hook()
            self._algorithm = self.plan.algorithm(stage, self.model)
            handle = self._watch_updates()
            self._run_epochs(train_loader, val_loader, stage.checkpoint)
            self.result = self._finish_run(stage)
            self._emit("on_phase_end", self.result)
        finally:
            if handle is not None:
                handle.remove()
            self._stage = None
        return self.result

    def _mark_stage_start(self, checkpoint: Optional[dict]) -> None:
        """Keep the state the stage begins from, after restoring a checkpoint's.

        The stage's optimizer, projection set and preconditioner are built
        from this state, so a resume must build them from it too.
        """
        start = (checkpoint or {}).get(constants.CheckpointKey.STAGE_START)
        generator = self.model.generator
        if start is not None:
            self.model.load_state_dict(start["model"])
            rng.set_state(start["random"])
            if generator is not None and start["generator"] is not None:
                generator.set_state(start["generator"])
        self._stage_start = {
            "model": copy.deepcopy(self.model.state_dict()),
            "random": rng.get_state(),
            "generator": None if generator is None else generator.get_state(),
        }

    def _run_epochs(
        self,
        train_loader: Optional[torch.utils.data.DataLoader],
        val_loader: Optional[torch.utils.data.DataLoader],
        checkpoint: Optional[dict],
    ) -> None:
        """Run epochs of the current stage until a stop condition is met."""
        self.t_start = time()

        # Record dataset size for algorithms that need it (e.g. mini-batch ELBO).
        if train_loader is not None:
            try:
                self.dataset_size = len(train_loader.dataset)  # type: ignore[arg-type]
            except TypeError:
                self.dataset_size = None  # IterableDataset has no len().
        self.num_batches = _count_batches(train_loader)

        self.logger.info(
            "training %s with %s", type(self.model).__name__, self.settings
        )

        if checkpoint:
            self._resume(checkpoint, val_loader)

        while self.limit is None and self.convergence is None:
            self.epoch += 1
            self.model.train()
            self._emit(
                "on_epoch_start",
                callbacks_module.EpochStartEvent(self.epoch, self.iterations),
            )
            before = self.iterations
            train_loss, train_metrics = self.run_epoch(train_loader, val_loader)
            if self.iterations == before:
                raise errors.InvalidArgumentValueError(
                    "Training loader yielded no batches."
                )
            if train_loss is not None:
                self.epoch_train_losses.append(train_loss)

            val_loss, val_metrics = self._val_epoch(val_loader)

            if self.limit is None and self.convergence is None:
                self.convergence = self.algorithm.after_epoch(
                    self.epoch_train_losses, self.epoch_val_losses
                )
                if (
                    self.settings.epochs is not None
                    and self.epoch >= self.settings.epochs
                ):
                    self.limit = training_lib.Limit.EPOCHS

            self._emit(
                "on_epoch_end",
                callbacks_module.EpochEndEvent(
                    self.epoch,
                    self.iterations,
                    train_loss,
                    val_loss,
                    train_metrics,
                    val_metrics,
                ),
            )

            if (
                self.settings.checkpoint_every > 0
                and self.epoch % self.settings.checkpoint_every == 0
            ):
                self._checkpoint_due = True
            self._save_due_checkpoint()

        self.t_end = time()
        self.procedure_duration = self.t_end - self.t_start
        self.logger.info(
            f"stopped due to {self._stop_description()} after "
            f"{self.iterations} iterations. total time: "
            f"{self.procedure_duration:.2f} seconds"
        )

    def run_epoch(
        self,
        loader: Optional[torch.utils.data.DataLoader],
        val_loader: Optional[torch.utils.data.DataLoader] = None,
    ) -> tuple[Optional[float], dict[str, float]]:
        """Run one full epoch and return ``(avg_loss, metrics_dict)``.

        Iterate the loader once or execute one self-contained step.
        Validation has its own observations and never checks training stops.

        Args:
            loader: DataLoader for the current epoch, or ``None`` for
                loader-free training / evaluation.
            val_loader: Optional DataLoader used for mid-epoch validation.

        Returns:
            Tuple of (avg_loss, metrics_dict) where metrics_dict maps each
            metric name to its epoch-averaged value.
        """
        mode = (
            constants.ProcedureStage.TRAIN
            if self.model.training
            else constants.ProcedureStage.VAL
        )
        loss_ = helpers.AverageMeter()
        metric_meters: dict[str, helpers.AverageMeter] = {}

        batches: Iterable = (None,) if loader is None else loader
        training = self.model.training
        if training:
            batches = self._begin_training_epoch(batches)
            loss_, metric_meters = self._train_loss, self._train_meters
        loss: Optional[ch.Tensor] = None
        for batch in batches:
            if self.model.training:
                loss = self.train_step(batch)
                self._epoch_batches += 1
                metrics = {
                    **{
                        f"loss_{role}": float(value)
                        for role, value in self._last_step.losses.items()
                    },
                    **self._last_step.metrics,
                }
                if loss is not None:
                    loss_.update(loss.item())
            elif batch is None:
                evaluation = self.model.evaluate()
                raw = evaluation.get("loss")
                if raw is not None:
                    loss = ch.as_tensor(raw).detach()
                    loss_.update(loss.item())
                metrics = {
                    name: value for name, value in evaluation.items() if name != "loss"
                }
            else:
                loss = self.val_step(batch)
                loss_.update(loss.item())
                metrics = self.model.batch_metrics()
            for name, value in metrics.items():
                if name not in metric_meters:
                    metric_meters[name] = helpers.AverageMeter()
                metric_meters[name].update(float(value))
            if self.model.training:
                if self.num_batches is None or self._epoch_batches < self.num_batches:
                    self._save_due_checkpoint()
                if self.should_stop():
                    break
                self._validate(val_loader)
                if self.convergence is not None:
                    break
        if training:
            self._epoch_batches, self._in_epoch = 0, False
        self._log_epoch_summary(mode, loss_, metric_meters)
        self.model.post_epoch_hook(self.epoch, self.model.training, loss)
        return loss_.avg if loss_.count else None, {
            name: meter.avg for name, meter in metric_meters.items()
        }

    def _begin_training_epoch(self, batches: Iterable) -> Iterable:
        """Start counting an epoch's batches, skipping those a resume took.

        The skipped batches are drawn again under the epoch's first random
        state, so a loader's own draws replay; the run's state then returns
        to where the checkpoint left it.
        """
        skip, self._skip_batches = self._skip_batches, 0
        self._epoch_batches, self._in_epoch = skip, True
        if not skip:
            self._train_loss, self._train_meters = helpers.AverageMeter(), {}
        self._epoch_rng = rng.get_state()
        if not skip:
            return batches
        resumed, self._resume_rng = self._resume_rng, None
        if resumed is None:
            return itertools.islice(batches, skip, None)
        epoch_start, current = resumed
        rng.set_state(epoch_start)
        iterator = iter(batches)
        for _ in itertools.islice(iterator, skip):
            pass
        rng.set_state(current)
        return iterator

    def train_step(self, batch: Optional[Iterable]) -> Optional[ch.Tensor]:
        """Execute one logical step and record only completed updates."""
        timing = self.settings.record_times
        if timing and self._commit_started is None:
            self._commit_started = perf_counter()
        self._in_step = True
        try:
            result = self.algorithm.step(batch)
        finally:
            self._in_step = False
        self._last_step = result
        if timing and any(result.updates.values()):
            committed = sum(result.updates.values())
            elapsed = perf_counter() - (self._commit_started or 0.0)
            self._update_times.extend([elapsed / committed] * committed)
            self._commit_started = None
        if not self._hooked:
            for name, count in result.updates.items():
                for _ in range(count):
                    self._emit_update(name, result.metrics)
        for name, count in result.updates.items():
            self._updates[name] = self._updates.get(name, 0) + count
        if result.loss is not None and any(result.updates.values()):
            self.train_losses.append(result.loss)
        if any(
            count
            for name, count in result.updates.items()
            if name == "optimizer" or name in self.model.optimizers
        ):
            self._record_step()
        self.iterations += 1
        return result.loss

    def _stage_args(self) -> tuple:
        """Return the stage's criterion arguments, or none for the model's own."""
        if self._stage is None or self._stage.criterion is None:
            return ()
        return (self._stage.criterion,)

    def _record_step(self) -> None:
        """Record the gradient norm and (when enabled) param vector.

        The gradient norm is computed and stored in ``_last_grad_norm`` every
        step so it is always available for logging. Parameter vector recording
        is skipped when ``record_params_every == 0`` (the default) to avoid
        materialising full-size tensors for large models.
        """
        self._last_grad_norm = self._compute_grad_norm()

        # Skip full parameter-vector operations for large models.
        self.grad_norms.append(self._last_grad_norm)
        if self.settings.record_params_every == 0:
            return

        param_vec = ch.nn.utils.parameters_to_vector(
            [p.contiguous() for p in self.model.parameters() if p.requires_grad]
        ).detach()
        decay = self.settings.ema_decay
        if self._ema_sum is None:
            self._ema_sum = ch.zeros_like(param_vec)
        self._ema_sum = decay * self._ema_sum + (1 - decay) * param_vec
        self._ema_steps += 1
        self._final_params = param_vec
        # Sample history by completed updates even when batches accumulate.
        if (self._ema_steps - 1) % self.settings.record_params_every == 0:
            self.param_history.append(param_vec)

    def _compute_grad_norm(self) -> float:
        """Compute the global L2 gradient norm without materialising the parameter vector.

        Iterates over per-parameter gradient norms and combines them into a
        single scalar, avoiding the memory cost of concatenating all gradients.

        Returns:
            Global L2 gradient norm, or 0.0 if no parameters have gradients.
        """
        norms = [
            p.grad.detach().norm()
            for p in self.model.parameters()
            if p.requires_grad and p.grad is not None
        ]
        return ch.stack(norms).norm().item() if norms else 0.0

    def val_step(self, batch: Iterable) -> ch.Tensor:
        """Run a single validation step on the given batch and return the loss.

        Delegates to ``model.compute_val_loss(batch)`` so subclasses can
        override train and val loss separately.
        """
        loss = self.model.compute_val_loss(batch, *self._stage_args())
        if loss.ndim > 0:
            loss = loss.sum(0)
        return loss.detach()

    def _stop_description(self) -> str:
        """Return the budget reached and the criterion met, as recorded."""
        parts = []
        if self.limit is not None:
            parts.append(f"limit {self.limit}")
        if self.convergence is not None:
            parts.append(str(self.convergence))
        return ", ".join(parts)

    def should_stop(self) -> bool:
        """Check the iteration budget and the algorithm's step decision.

        Records the budget reached in ``limit`` and the criterion met in
        ``convergence``; both when they coincide on this step.

        Returns:
            Whether to stop this run.
        """
        if (
            self.settings.iterations is not None
            and self.iterations >= self.settings.iterations
        ):
            self.limit = training_lib.Limit.ITERATIONS
        decision = self.algorithm.after_step(self._last_step)
        if isinstance(decision, criteria.Convergence):
            self.convergence = decision
        elif decision is not None:
            self.convergence = criteria.Convergence(
                True,
                criteria.StopCriterion.MODEL,
                0.0,
                0.0,
                self.iterations,
                message=str(decision),
            )
        return self.limit is not None or self.convergence is not None

    def _validate(self, val_loader: Optional[torch.utils.data.DataLoader]) -> None:
        """Run mid-epoch validation if the configured interval has been reached.

        No-op when the model is not training, ``val_loader`` is ``None``,
        ``val_interval`` is unset, or the current step does not fall on the
        interval boundary.

        Args:
            val_loader: DataLoader for the validation set, or ``None``.
        """
        if (
            not self.model.training
            or val_loader is None
            or self.settings.val_interval is None
            or self.iterations % self.settings.val_interval != 0
        ):
            return
        self._emit(
            "on_validation_start",
            callbacks_module.ValidationStartEvent(self.epoch, self.iterations),
        )
        try:
            loss, metrics = self._val_epoch(val_loader, end_of_epoch=False)
        finally:
            self.model.train()
        self._emit(
            "on_validation_end",
            callbacks_module.ValidationEndEvent(
                self.epoch, self.iterations, loss, metrics
            ),
        )

    def update_best(self, loss: ch.Tensor) -> None:
        """Compare one validation pass with earlier passes at their own iterates."""
        if (
            self._best_index is None
            or loss.item() < self.val_losses[self._best_index].item()
        ):
            self._best_index = len(self.val_losses) - 1
            self._best_params = self._final_params
            self._save_best_model_state()

    def _save_best_model_state(self) -> None:
        """Persist the current model weights as the best checkpoint.

        Writes to disk when ``checkpoint_dir`` is set.  Falls back to an
        in-memory ``state_dict`` copy when ``record_params_every > 0``
        and no disk target is configured.  When neither condition holds the
        method is a no-op and only the loss/param indices are tracked.
        """
        ckpt_dir = self.settings.checkpoint_dir
        if ckpt_dir is not None:
            ckpt_path = os.path.join(ckpt_dir, constants.CKPT_NAME_BEST)
            ch.save(self.model.state_dict(), ckpt_path)
            self._best_model_state = ckpt_path
            return

        if self.settings.record_params_every > 0:
            self._best_model_state = copy.deepcopy(self.model.state_dict())
            return

        # Neither disk nor in-memory saving is active; track indices only.
        self._best_model_state = None

    def _log_epoch_summary(
        self,
        mode: constants.ProcedureStage,
        loss_: helpers.AverageMeter,
        metric_meters: dict[str, helpers.AverageMeter],
    ) -> None:
        """Emit the single end-of-epoch log line.

        Args:
            mode: Current procedure stage (``TRAIN`` or ``VAL``).
            loss_: Epoch-averaged loss meter.
            metric_meters: Per-metric average meters for the epoch.
        """
        grad_norm_str = (
            f" grad_norm={self._last_grad_norm:.3e}"
            if self._last_grad_norm is not None
            else ""
        )
        metrics_str = "".join(f" {k}={m.avg:.4f}" for k, m in metric_meters.items())
        self.logger.info(
            f"[{mode}] epoch={self.epoch} step={self.iterations} "
            f"loss={loss_.avg:.4f}{metrics_str}{grad_norm_str}"
        )

    @ch.no_grad()
    def _val_epoch(
        self,
        val_loader: Optional[torch.utils.data.DataLoader],
        *,
        end_of_epoch: bool = True,
    ) -> tuple[Optional[float], dict[str, float]]:
        """Record one mean loss per validation pass, including interval checks."""
        self.model.eval()
        loss, metrics = self.run_epoch(val_loader)
        if loss is not None:
            observed = ch.tensor(loss, dtype=ch.float64)
            self.val_losses.append(observed)
            if self.param_history:
                self.val_param_history_indices.append(len(self.param_history) - 1)
            self.update_best(observed)
            # Only the configured passes advance patience and the plateau.
            if end_of_epoch == (self.settings.validation_pass == "epoch"):
                self.epoch_val_losses.append(loss)
                self.algorithm.after_validation(loss)
                if not end_of_epoch and self.limit is None and self.convergence is None:
                    self.convergence = self.algorithm.check_patience(
                        self.epoch_val_losses
                    )
        return loss, metrics

    def checkpoint_state(self) -> dict:
        """Return a checkpoint a later run resumes from, bit for bit.

        Holds the weights, every optimizer and scheduler by role, the
        algorithm's and the model's own state, the progress counters and
        histories, the best model, the random states (``model.generator``
        and the global generator it seeded), the phase, and the position in
        the epoch (``batch_in_epoch``: training batches already taken). A
        resumed run skips them, so the loader must replay the same epoch
        order, for instance by being seeded.

        Valid at an epoch end and at an interval validation, not inside an
        update or between the batches of an accumulated one.

        Returns:
            The checkpoint, to pass as ``checkpoint`` to ``run``.

        Raises:
            InvalidArgumentValueError: Without a running stage, inside an
                update, mid-accumulation, or after an epoch's last batch
                before its end.
        """
        if self._stage is None or self._algorithm is None:
            raise errors.InvalidArgumentValueError(
                "Checkpoint while a stage is running."
            )
        if self._in_step or not self._algorithm.at_boundary():
            raise errors.InvalidArgumentValueError(
                "Checkpoint between updates: this one is inside an update or "
                "between the batches of an accumulated one."
            )
        if (
            self._in_epoch
            and self.num_batches is not None
            and self._epoch_batches >= self.num_batches
        ):
            raise errors.InvalidArgumentValueError(
                "Checkpoint at the epoch's end, not after its last batch."
            )
        keys = constants.CheckpointKey
        best = self._best_model_state
        if isinstance(best, str):
            best = ch.load(best, weights_only=True)
        states: dict[str, object] = {constants.GLOBAL_STATE: rng.get_state()}
        if self._in_epoch:
            states[constants.EPOCH_STATE] = self._epoch_rng
        if self.model.generator is not None:
            states[constants.GENERATOR_STATE] = self.model.generator.get_state()
        return {
            keys.MODEL: copy.deepcopy(self.model.state_dict()),
            keys.OPTIMIZERS: {
                role: copy.deepcopy(optimizer.state_dict())
                for role, optimizer in self.model.optimizers.items()
            },
            keys.SCHEDULERS: {
                role: copy.deepcopy(schedule.state_dict())
                for role, schedule in self.model.schedules.items()
                if schedule is not None
            },
            keys.ALGORITHM: copy.deepcopy(self._algorithm.state_dict()),
            keys.TRAINING_STATE: copy.deepcopy(self.model.training_state()),
            keys.EPOCH: self.epoch - int(self._in_epoch),
            keys.ITERATIONS: self.iterations,
            keys.BATCH_IN_EPOCH: self._epoch_batches,
            keys.PHASE: self._stage.name,
            keys.PROGRESS: copy.deepcopy(
                {name: getattr(self, name) for name in _PROGRESS_FIELDS}
            ),
            keys.BEST_MODEL: copy.deepcopy(best),
            keys.RANDOM_STATES: states,
            keys.EPOCH_MEANS: (
                copy.deepcopy((vars(self._train_loss), self._meter_states()))
                if self._in_epoch
                else None
            ),
            keys.WARM_START: self._warm_run and self._warm_run.state_dict(),
            keys.WARM_START_MODEL: self._warm_model,
            keys.COMPLETED: [run.state_dict() for run in self._completed],
            keys.POLICY: copy.deepcopy(self.phase_policy.state_dict()),
            keys.STAGE_START: self._stage_start,
        }

    def _meter_states(self) -> dict[str, dict]:
        """Return the training metrics' running sums and counts by name."""
        return {name: vars(meter) for name, meter in self._train_meters.items()}

    def _resume(
        self, checkpoint: dict, val_loader: Optional[torch.utils.data.DataLoader]
    ) -> None:
        """Restore the stage's state from a checkpoint, before its first epoch.

        A checkpoint from before roles carries the epoch, weights and
        optimizer alone; it restores those and runs one validation pass.

        Raises:
            ValueError: If the checkpoint was saved in another phase.
        """
        keys = constants.CheckpointKey
        phase = checkpoint.get(keys.PHASE)
        if self._stage is not None and phase not in (None, self._stage.name):
            raise ValueError(
                f"the checkpoint was saved in {phase!r}; a resume begins in "
                f"the phase it was saved in, not in {self._stage.name!r}."
            )
        self.model._load_checkpoint(checkpoint)  # pylint: disable=protected-access
        self.epoch = checkpoint.get(keys.EPOCH, 0)
        if keys.PROGRESS not in checkpoint:
            if val_loader is not None:
                with ch.no_grad():
                    self.model.eval()
                    self.run_epoch(val_loader)
                self.model.train()
            return
        self.algorithm.load_state_dict(checkpoint.get(keys.ALGORITHM) or {})
        self.iterations = checkpoint[keys.ITERATIONS]
        self._skip_batches = checkpoint[keys.BATCH_IN_EPOCH]
        for name, value in copy.deepcopy(checkpoint[keys.PROGRESS]).items():
            setattr(self, name, value)
        self._restore_limit()
        self._restore_best(checkpoint.get(keys.BEST_MODEL))
        self._restore_epoch_means(checkpoint.get(keys.EPOCH_MEANS))
        states = checkpoint.get(keys.RANDOM_STATES) or {}
        current = states.get(constants.GLOBAL_STATE)
        if current is None:
            return
        if self._skip_batches:
            self._resume_rng = (states[constants.EPOCH_STATE], current)
        else:
            rng.set_state(current)

    def _restore_limit(self) -> None:
        """Meet the budget of a checkpoint saved as the stage ended."""
        iterations, epochs = self.settings.iterations, self.settings.epochs
        if iterations is not None and self.iterations >= iterations:
            self.limit = training_lib.Limit.ITERATIONS
        elif epochs is not None and self.epoch >= epochs:
            self.limit = training_lib.Limit.EPOCHS

    def _restore_epoch_means(self, means: Optional[tuple]) -> None:
        """Take back the running means of the epoch the checkpoint was inside."""
        if means is None:
            return
        loss, metrics = copy.deepcopy(means)
        self._train_loss = helpers.AverageMeter()
        vars(self._train_loss).update(loss)
        self._train_meters = {}
        for name, state in metrics.items():
            self._train_meters[name] = helpers.AverageMeter()
            vars(self._train_meters[name]).update(state)

    def _restore_best(self, state: Optional[dict]) -> None:
        """Take back the best model state, on disk when a directory is set."""
        self._best_model_state = state
        ckpt_dir = self.settings.checkpoint_dir
        if state is not None and ckpt_dir is not None:
            path = os.path.join(ckpt_dir, constants.CKPT_NAME_BEST)
            ch.save(state, path)
            self._best_model_state = path

    def _save_due_checkpoint(self) -> None:
        """Write a due periodic checkpoint once no update is half accumulated."""
        if self._checkpoint_due and self.algorithm.at_boundary():
            self._checkpoint_due = False
            self._save_periodic_checkpoint()

    def _save_periodic_checkpoint(self) -> None:
        """Write ``checkpoint_state`` to ``checkpoint_dir`` for resuming.

        Written as ``CKPT_NAME_LATEST`` after an epoch; a no-op without the
        directory.
        """
        ckpt_dir = self.settings.checkpoint_dir
        if ckpt_dir is None:
            return
        ckpt_path = os.path.join(ckpt_dir, constants.CKPT_NAME_LATEST)
        ch.save(self.checkpoint_state(), ckpt_path)
        self.logger.info(f"Saved checkpoint at epoch {self.epoch} to {ckpt_path}.")

    def _finish_run(self, stage: Stage) -> RunResult:
        """Stack the run's histories and return its record."""
        self.stacked_train_losses = (
            ch.stack(self.train_losses) if self.train_losses else ch.tensor([])
        )
        self.stacked_val_losses = (
            ch.stack(self.val_losses) if self.val_losses else ch.tensor([])
        )
        self.stacked_param_history = (
            ch.stack(self.param_history) if self.param_history else ch.empty(0)
        )
        self.stacked_grad_norms = ch.tensor(self.grad_norms)
        return RunResult(
            stage=stage.kind,
            phase=None if stage.warm_start else stage.phase,
            algorithm=self.algorithm.describe(
                None if stage.warm_start else self.phase_policy
            ),
            config=stage.config.model_copy(),
            param_history=self.stacked_param_history,
            train_losses=self.stacked_train_losses,
            val_losses=self.stacked_val_losses,
            grad_norms=self.stacked_grad_norms,
            best_index=self._best_index,
            best_params=self._best_params,
            final_params=self._final_params,
            ema_sum=self._ema_sum,
            ema_steps=self._ema_steps,
            iterations=self.iterations,
            epochs=self.epoch,
            seconds=time() - self.t_start,
            metrics=dict(self.algorithm.run_metrics()),
            updates=dict(self._updates),
            update_times=ch.tensor(self._update_times, dtype=ch.float64),
            limit=self.limit,
            convergence=self.convergence,
        )

    def restore_best_weights(self) -> None:
        """Restore model weights from the best validation loss checkpoint.

        Handles both in-memory state dicts and filesystem paths produced
        by disk-based checkpointing.  No-op if no checkpoint is available.
        """
        if self._best_model_state is None:
            return
        if isinstance(self._best_model_state, str):
            state = ch.load(self._best_model_state, weights_only=True)
            self.model.load_state_dict(state)
        else:
            self.model.load_state_dict(self._best_model_state)
        self.logger.info("Restored model weights from best checkpoint.")

    @ch.no_grad()
    def eval_model(
        self, loader: torch.utils.data.DataLoader, store: Optional[Store] = None
    ):
        """Evaluate the model on a held-out set and return metrics.

        Args:
            loader: DataLoader for the evaluation set.
            store: Optional cox store for saving results.

        Returns:
            Dict with keys 'test_loss' and 'time', plus any keys from
            ``model.batch_metrics()``.
        """
        start_time = time()

        if store is not None:
            store.add_table(constants.EVAL_LOGS_TABLE, constants.EVAL_LOGS_SCHEMA)

        self.model.eval()
        test_loss, test_metrics = self.run_epoch(loader)

        log_info = {"test_loss": test_loss, "time": time() - start_time, **test_metrics}
        if store:
            store[constants.EVAL_LOGS_TABLE].append_row(log_info)
        return log_info

    @property
    def val_param_history(self) -> Optional[ch.Tensor]:
        """Return parameter history at validation steps, or None if not recorded."""
        if self.stacked_param_history.numel() == 0:
            return None
        return self.stacked_param_history[self.val_param_history_indices]

    @property
    def best_model_state(self):
        """Return the saved state dict from the best validation loss step."""
        return self._best_model_state

    @property
    def best_params(self) -> Optional[ch.Tensor]:
        """Return the last run's iterate at its best validation loss, or None."""
        return self.result.best_params if self.result else None

    @property
    def best_loss(self) -> Optional[ch.Tensor]:
        """Return the last run's best validation loss, or None."""
        return self.result.best_loss if self.result else None

    @property
    def final_params(self) -> Optional[ch.Tensor]:
        """Return the last run's final iterate, or None."""
        return self.result.final_params if self.result else None

    @property
    def final_loss(self) -> Optional[ch.Tensor]:
        """Return the last run's final validation loss, or None."""
        return self.result.final_loss if self.result else None

    @property
    def ema_params(self) -> Optional[ch.Tensor]:
        """Return the last run's moving average of the iterates, or None."""
        return self.result.ema_params if self.result else None

    @property
    def avg_params(self) -> Optional[ch.Tensor]:
        """Return the last run's averaged iterate, or None."""
        return self.result.avg_params if self.result else None


def _saved_in_warm_start(checkpoint: dict) -> bool:
    """Return whether a checkpoint was saved during a warm start."""
    return (
        checkpoint.get(constants.CheckpointKey.PHASE) == constants.StageKind.WARM_START
    )


def _count_batches(loader: Optional[torch.utils.data.DataLoader]) -> Optional[int]:
    """Return the batches per epoch: one without a loader, None if unsized."""
    if loader is None:
        return 1
    try:
        return len(loader)
    except TypeError:
        return None

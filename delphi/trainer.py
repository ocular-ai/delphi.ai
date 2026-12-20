# Author: pstefanou12@
"""Module used for training models."""

from collections.abc import Iterable, Mapping
import copy
import logging
import os
from time import perf_counter, time
from typing import Optional, Union
import warnings

from cox.store import Store
import torch as ch
import torch.utils.data

from delphi import callbacks as callbacks_module
from delphi.algorithms import base as algorithms
from delphi.algorithms import convergence as criteria
from delphi.algorithms.convergence import Convergence
from delphi.algorithms.phases import PhasePolicy
from delphi.algorithms.plan import TrainingPlan
from delphi.base.errors import InvalidArgumentValueError
import delphi.delphi
from delphi.sampling import rng
import delphi.training
from delphi.utils import constants, helpers

# Keep the existing public result types available from delphi.trainer.
RunResult = delphi.training.RunResult
ProcedureResult = delphi.training.ProcedureResult
Stage = delphi.training.Stage


class Trainer:  # pylint: disable=too-many-instance-attributes
    """Trainer class for fitting delphi models using iterative optimization."""

    def __init__(
        self,
        plan: TrainingPlan,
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
        if not isinstance(plan, TrainingPlan):
            raise InvalidArgumentValueError("Trainer requires a TrainingPlan.")
        self.plan = plan
        self.model = plan.model
        self.settings = delphi.training.RunSettings.from_config(plan.main)
        self._algorithm: Optional[algorithms.Algorithm] = None
        self.logger: logging.Logger = logging.getLogger(__name__)
        self._store: Optional[Store] = store
        self._callbacks = callbacks
        self._handlers: callbacks_module.Handlers = {}

        self._stage: Optional[Stage] = None
        self.result: Optional[RunResult] = None
        self.procedure: Optional[ProcedureResult] = None
        self.phase_policy: PhasePolicy = plan.phase_policy()
        self._reset_run_state()

    @classmethod
    def fit(  # pylint: disable=too-many-arguments
        cls,
        model: delphi.delphi.DelphiModel,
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
            checkpoint: Checkpoint to resume the first phase from.
            adopt: Whether ``model.adopt`` takes the result. Pass False for
                a nested solve whose record the caller reads itself.

        Returns:
            The record of the procedure.

        Raises:
            InvalidArgumentValueError: For an unknown callback event.
            ValueError: As ``run``.
        """
        trainer = cls(
            TrainingPlan(model, config=config, algorithm=algorithm),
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
            raise InvalidArgumentValueError(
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

        self.t_start: float = 0.0
        self.t_end: Optional[float] = None
        self.procedure_duration: Optional[float] = None
        self._best_loss_index: Optional[int] = None
        self._best_param_index: Optional[int] = None
        # Either a state_dict (in-memory) or a filesystem path (disk) to the
        # best checkpoint; None when neither saving mode is active.
        self._best_model_state: Optional[Union[dict, str]] = None
        self.limit: Optional[delphi.training.Limit] = None
        self.convergence: Optional[criteria.Convergence] = None
        # Size of the training dataset; set by train_model for ELBO scaling etc.
        self.dataset_size: Optional[int] = None

        self._updates: dict[str, int] = {}
        self._last_step = delphi.training.StepResult()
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
            checkpoint: Optional checkpoint dict to resume the first phase from.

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
            checkpoint: Optional checkpoint dict to resume the first phase from.
            adopt: Whether ``model.adopt`` takes the result before
                ``on_fit_end``.

        Returns:
            The record of the procedure.

        Raises:
            InvalidArgumentValueError: For an unknown callback event.
            ValueError: If train_loader has no samples (mapped datasets only),
                or a checkpoint is given alongside a warm start.
        """
        if train_loader is not None:
            try:
                if len(train_loader.dataset) == 0:  # type: ignore[arg-type]
                    raise ValueError("No datapoints in train loader.")
            except TypeError:
                pass  # IterableDataset does not support len().
        if checkpoint and self.plan.warm_start is not None:
            raise ValueError(
                "a checkpoint resumes one run's optimizer and scheduler, and "
                "cannot resume a procedure that begins with a warm start."
            )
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
        warm_start = None
        # Criteria drawing from torch.distributions cannot take a generator.
        with rng.fork(self.model.generator):
            if self.plan.warm_start is not None:
                warm_start = self._run_stage(
                    self.plan.warm_start, train_loader, val_loader
                )
                self.model.post_warm_start_hook(warm_start)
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

    def _emit_update(self, role: str, metrics: Mapping[str, float]) -> None:
        """Pass one committed update of a role to the ``on_update`` callbacks."""
        index = self._role_updates.get(role, 0) + 1
        self._role_updates[role] = index
        event = callbacks_module.UpdateEvent(role, index, self.iterations + 1, metrics)
        for function in self._handlers["on_update"]:
            function(self, self.model, event)

    def _watch_updates(self):
        """Emit ``on_update`` from the optimizer's step, after its other hooks.

        Returns:
            The hook's handle, or None when nothing listens or the algorithm
            has no optimizer, whose updates ``train_step`` then counts.
        """
        self._hooked = False
        if "on_update" not in self._handlers:
            return None
        optimizer = getattr(self._algorithm, "optimizer", None)
        if optimizer is None:
            return None
        self._hooked = True

        def after_step(_optimizer, _args, _kwargs) -> None:
            self._emit_update("main", self.model.batch_metrics())

        return optimizer.register_step_post_hook(after_step)

    def _train_phases(
        self,
        train_loader: Optional[torch.utils.data.DataLoader],
        val_loader: Optional[torch.utils.data.DataLoader],
        checkpoint: Optional[dict],
    ) -> tuple[
        tuple[RunResult, ...],
        str,
        Optional[Convergence],
        Optional[delphi.training.Limit],
    ]:
        """Run phases until the policy settles or ``max_phases`` caps them.

        Every finished phase is evaluated, including the last one a cap
        allows. The policy changes the problem only if another phase follows.

        Returns:
            The phases' records in order, why no further phase ran, the
            criterion the last phase met, if any, and ``Limit.PHASES`` when
            ``max_phases`` ended them.
        """
        phases: list[RunResult] = []
        policy = self.phase_policy = self.plan.phase_policy()
        while True:
            stage = Stage(
                name=f"phase {len(phases) + 1}",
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
                limit = delphi.training.Limit.PHASES if capped else None
                return tuple(phases), reason, met, limit
            policy.prepare_next()

    def _phase_stop(
        self,
        policy: PhasePolicy,
        run: RunResult,
        met: Optional[Convergence],
    ) -> Optional[str]:
        """Return why the procedure ends after this phase, or None.

        A model that overrides ``post_phase_hook`` decides for itself.
        """
        model_stop, model_reason = self.model.post_phase_hook(run)
        if met is not None:
            return str(met.criterion)
        overridden = (
            type(self.model).post_phase_hook
            is not delphi.delphi.DelphiModel.post_phase_hook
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
        self.settings = delphi.training.RunSettings.from_config(stage.config)
        handle = None
        try:
            self._emit("on_phase_start", callbacks_module.PhaseStartEvent(stage))
            self.model.to(self.settings.device)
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
            self.epoch = checkpoint.get(constants.CheckpointKey.EPOCH, 0)
            if val_loader is not None:
                with ch.no_grad():
                    self.model.eval()
                    self.run_epoch(val_loader)
                self.model.train()

        while True:
            self.epoch += 1
            self.model.train()
            self._emit(
                "on_epoch_start",
                callbacks_module.EpochStartEvent(self.epoch, self.iterations),
            )
            before = self.iterations
            train_loss, train_metrics = self.run_epoch(train_loader, val_loader)
            if self.iterations == before:
                raise InvalidArgumentValueError("Training loader yielded no batches.")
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
                    self.limit = delphi.training.Limit.EPOCHS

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
                self._save_periodic_checkpoint()

            if self.limit is not None or self.convergence is not None:
                self.t_end = time()
                self.procedure_duration = self.t_end - self.t_start
                self.logger.info(
                    f"stopped due to {self._stop_description()} after "
                    f"{self.iterations} iterations. total time: "
                    f"{self.procedure_duration:.2f} seconds"
                )
                break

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

        batches = (None,) if loader is None else loader
        loss: Optional[ch.Tensor] = None
        for batch in batches:
            if self.model.training:
                loss = self.train_step(batch)
                metrics = self._last_step.metrics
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
                if self.should_stop():
                    break
                self._validate(val_loader)
        self._log_epoch_summary(mode, loss_, metric_meters)
        self.model.post_epoch_hook(self.epoch, self.model.training, loss)
        return loss_.avg if loss_.count else None, {
            name: meter.avg for name, meter in metric_meters.items()
        }

    def train_step(self, batch: Optional[Iterable]) -> Optional[ch.Tensor]:
        """Execute one logical step and record only completed updates."""
        timing = self.settings.record_times
        if timing and self._commit_started is None:
            self._commit_started = perf_counter()
        result = self.algorithm.step(batch)
        self._last_step = result
        if timing and any(result.updates.values()):
            committed = sum(result.updates.values())
            elapsed = perf_counter() - (self._commit_started or 0.0)
            self._update_times.extend([elapsed / committed] * committed)
            self._commit_started = None
        if "on_update" in self._handlers and not self._hooked:
            for name, count in result.updates.items():
                for _ in range(count):
                    self._emit_update(name, result.metrics)
        for name, count in result.updates.items():
            self._updates[name] = self._updates.get(name, 0) + count
        if result.loss is not None and any(result.updates.values()):
            self.train_losses.append(result.loss)
        if result.updates.get("optimizer", 0):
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
            self.limit = delphi.training.Limit.ITERATIONS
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
            self._best_loss_index is None
            or loss.item() < self.val_losses[self._best_loss_index].item()
        ):
            self._best_loss_index = len(self.val_losses) - 1
            self._best_param_index = (
                len(self.param_history) - 1 if self.param_history else None
            )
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
        return loss, metrics

    def _save_periodic_checkpoint(self) -> None:
        """Write a full training checkpoint to disk for resumability.

        Saves model weights, optimizer state, scheduler state, epoch
        counter, and the model's generator state.  Written to
        ``checkpoint_dir`` as ``CKPT_NAME_LATEST``; a no-op without it.
        """
        ckpt_dir = self.settings.checkpoint_dir
        if ckpt_dir is None:
            return

        checkpoint = {
            constants.CheckpointKey.EPOCH: self.epoch,
            constants.CheckpointKey.MODEL: self.model.state_dict(),
            constants.CheckpointKey.OPTIMIZER: (
                self.model.optimizer.state_dict()
                if self.model.optimizer is not None
                else None
            ),
            constants.CheckpointKey.SCHEDULER: (
                self.model.schedule.state_dict()
                if self.model.schedule is not None
                else None
            ),
            constants.CheckpointKey.RANDOM_STATES: (
                {}
                if self.model.generator is None
                else {constants.GENERATOR_STATE: self.model.generator.get_state()}
            ),
        }
        ckpt_path = os.path.join(ckpt_dir, constants.CKPT_NAME_LATEST)
        ch.save(checkpoint, ckpt_path)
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
            stage=stage.name,
            algorithm=self.algorithm.describe(
                None if stage.warm_start else self.phase_policy
            ),
            config=stage.config.model_copy(),
            param_history=self.stacked_param_history,
            train_losses=self.stacked_train_losses,
            val_losses=self.stacked_val_losses,
            grad_norms=self.stacked_grad_norms,
            best_loss_index=self._best_loss_index,
            best_param_index=self._best_param_index,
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


def _count_batches(loader: Optional[torch.utils.data.DataLoader]) -> Optional[int]:
    """Return the batches per epoch: one without a loader, None if unsized."""
    if loader is None:
        return 1
    try:
        return len(loader)
    except TypeError:
        return None

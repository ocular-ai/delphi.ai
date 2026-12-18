# Author: pstefanou12@
"""Module used for training models."""

from collections.abc import Iterable
import copy
import logging
import os
from time import time
from typing import Optional, Union

from cox.store import Store
import torch as ch
import torch.utils.data
from tqdm import tqdm

from delphi.algorithms import base as algorithms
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

    def __init__(self, plan: TrainingPlan, *, store: Optional[Store] = None):
        """Bind a resolved procedure and an optional experiment store.

        Args:
            plan: Validated model, algorithm selection and stage settings.
            store: Optional experiment log.
        """
        if not isinstance(plan, TrainingPlan):
            raise InvalidArgumentValueError("Trainer requires a TrainingPlan.")
        self.plan = plan
        self.model = plan.model
        self.settings = delphi.training.RunSettings.from_config(plan.main)
        self._algorithm: Optional[algorithms.Algorithm] = None
        self.logger: logging.Logger = logging.getLogger(__name__)
        self.store: Optional[Store] = store

        self._stage: Optional[Stage] = None
        self.result: Optional[RunResult] = None
        self.procedure: Optional[ProcedureResult] = None
        # Tracks whether the cox logs table has been created for this trainer.
        self._store_logs_ready: bool = False
        self._reset_run_state()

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

        self.t_start: float = 0.0
        self.t_end: Optional[float] = None
        self.procedure_duration: Optional[float] = None
        self._best_loss_index: Optional[int] = None
        self._best_param_index: Optional[int] = None
        # Either a state_dict (in-memory) or a filesystem path (disk) to the
        # best checkpoint; None when neither saving mode is active.
        self._best_model_state: Optional[Union[dict, str]] = None
        self.stop_reason: Optional[constants.StopReason] = None
        self.model_stop_reason: Optional[delphi.delphi.ModelStopReason] = None
        # Size of the training dataset; set by train_model for ELBO scaling etc.
        self.dataset_size: Optional[int] = None

        self._updates: dict[str, int] = {}
        self._last_step = delphi.training.StepResult()
        # Most recent global gradient L2 norm; set every step regardless of
        # record_params_every so it is always available for logging.
        self._last_grad_norm: Optional[float] = None

    def train_model(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        train_loader: Optional[torch.utils.data.DataLoader],
        val_loader: Optional[torch.utils.data.DataLoader],
        store: Optional[Store] = None,
        checkpoint: Optional[dict] = None,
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

        Args:
            train_loader: DataLoader for the training set, or ``None``.
            val_loader: DataLoader for the validation set, or ``None``.
            store: Optional cox store for logging epoch metrics.
            checkpoint: Optional checkpoint dict to resume the first phase from.

        Returns:
            The record of the procedure.

        Raises:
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
        if store is None:
            store = self.store
        if store is not None:
            # Metadata table captures hyperparameter config; the logs table
            # is created lazily in _log_epoch after the first epoch so its
            # schema can include model-specific metric columns.
            helpers.setup_store_with_metadata(self.plan.main, store)

        started = time()
        warm_start = None
        # Criteria drawing from torch.distributions cannot take a generator.
        with rng.fork(self.model.generator):
            if self.plan.warm_start is not None:
                warm_start = self._run_stage(
                    self.plan.warm_start, train_loader, val_loader, store
                )
                self.model.post_warm_start_hook(warm_start)
            phases, reason = self._train_phases(
                train_loader, val_loader, store, checkpoint
            )
        self.procedure = ProcedureResult(
            warm_start=warm_start,
            phases=phases,
            converged=self.algorithm.converged(phases[-1], reason),
            stop_reason=reason,
            seconds=time() - started,
        )
        self.logger.info(f"stopped after {len(phases)} phase(s): {reason}")
        self.model.post_training_hook()
        return self.procedure

    def _train_phases(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        train_loader: Optional[torch.utils.data.DataLoader],
        val_loader: Optional[torch.utils.data.DataLoader],
        store: Optional[Store],
        checkpoint: Optional[dict],
    ) -> tuple[tuple[RunResult, ...], Optional[str]]:
        """Run phases until the model stops them or ``max_phases`` caps them.

        Returns:
            The phases' records in order, and why no further phase ran.
        """
        phases: list[RunResult] = []
        while True:
            stage = Stage(
                name=f"phase {len(phases) + 1}",
                config=self.plan.main.model_copy(),
                previous=phases[-1] if phases else None,
                checkpoint=checkpoint,
            )
            run = self._run_stage(stage, train_loader, val_loader, store)
            phases.append(run)
            checkpoint = None
            cap = self.settings.max_phases
            if cap is not None and len(phases) >= cap:
                return tuple(phases), constants.ProcedureStop.PHASE_LIMIT
            stop, reason = self.algorithm.post_phase_hook(run)
            if stop:
                return tuple(phases), reason

    def _run_stage(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        stage: Stage,
        train_loader: Optional[torch.utils.data.DataLoader],
        val_loader: Optional[torch.utils.data.DataLoader],
        store: Optional[Store],
    ) -> RunResult:
        """Run a stage without changing the model's estimator config."""
        self._reset_run_state()
        self._stage = stage
        self.settings = delphi.training.RunSettings.from_config(stage.config)
        try:
            self.model.to(self.settings.device)
            if not stage.warm_start:
                self.model.pre_phase_hook()
            self._algorithm = self.plan.algorithm(stage, self.model)
            self._run_epochs(train_loader, val_loader, store, stage.checkpoint)
            self.result = self._finish_run(stage)
        finally:
            self._stage = None
        return self.result

    def _run_epochs(
        self,
        train_loader: Optional[torch.utils.data.DataLoader],
        val_loader: Optional[torch.utils.data.DataLoader],
        store: Optional[Store],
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
            before = self.iterations
            train_loss, train_metrics = self.run_epoch(train_loader, val_loader)
            if self.iterations == before:
                raise InvalidArgumentValueError("Training loader yielded no batches.")
            if train_loss is not None:
                self.epoch_train_losses.append(train_loss)

            val_loss, val_metrics = self._val_epoch(val_loader)

            if val_loss is not None:
                self.epoch_val_losses.append(
                    val_loss if isinstance(val_loss, float) else float(val_loss)
                )

            if self.stop_reason is None:
                self.stop_reason = self.algorithm.after_epoch(
                    self.epoch_train_losses, self.epoch_val_losses
                )
            if (
                self.stop_reason is None
                and self.settings.epochs is not None
                and self.epoch >= self.settings.epochs
            ):
                self.stop_reason = constants.StopReason.MAX_EPOCHS

            if store is not None:
                self._log_epoch(store, train_loss, val_loss, train_metrics, val_metrics)

            if (
                self.settings.checkpoint_every > 0
                and self.epoch % self.settings.checkpoint_every == 0
            ):
                self._save_periodic_checkpoint()

            if self.stop_reason is not None:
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
        iterator = tqdm(batches, leave=False, disable=not self.settings.tqdm)
        loss: Optional[ch.Tensor] = None
        for index, batch in enumerate(iterator):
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
                stop, self.stop_reason = self.should_stop()
                if stop:
                    break
                self._validate(val_loader)
            if self.settings.tqdm:
                iterator.set_description(
                    self.model.description(mode, self.epoch, index, loss_)
                )
        self._log_epoch_summary(mode, loss_, metric_meters)
        self.model.post_epoch_hook(self.epoch, self.model.training, loss)
        return loss_.avg if loss_.count else None, {
            name: meter.avg for name, meter in metric_meters.items()
        }

    def train_step(self, batch: Optional[Iterable]) -> Optional[ch.Tensor]:
        """Execute one logical step and record only completed updates."""
        result = self.algorithm.step(batch)
        self._last_step = result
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
        """Return the stop reason, with the model's own when it stopped."""
        if self.model_stop_reason is None:
            return str(self.stop_reason)
        return f"{self.stop_reason} ({self.model_stop_reason})"

    def should_stop(self) -> tuple[bool, Optional[constants.StopReason]]:
        """Check the hard iteration limit and the algorithm's step decision.

        Returns:
            Whether to stop this run and the reason recorded in its history.
        """
        if (
            self.settings.iterations is not None
            and self.iterations >= self.settings.iterations
        ):
            return True, constants.StopReason.MAX_ITERATIONS
        decision = self.algorithm.after_step(self._last_step, self.grad_norms)
        if decision is None:
            return False, None
        if isinstance(decision, constants.StopReason):
            return True, decision
        self.model_stop_reason = decision
        return True, constants.StopReason.MODEL_STOP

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
        try:
            self._val_epoch(val_loader, end_of_epoch=False)
        finally:
            self.model.train()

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

        Writes to disk when a checkpoint directory is available (via
        ``checkpoint_dir`` or an attached cox store).  Falls back to an
        in-memory ``state_dict`` copy when ``record_params_every > 0``
        and no disk target is configured.  When neither condition holds the
        method is a no-op and only the loss/param indices are tracked.
        """
        ckpt_dir = self._resolve_checkpoint_dir()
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

    def _resolve_checkpoint_dir(self) -> Optional[str]:
        """Return the directory for on-disk checkpoints, or None.

        Prefers the explicitly configured ``checkpoint_dir`` arg; falls back
        to ``store.path`` when a cox store is attached to the trainer.
        The caller is responsible for ensuring the directory exists.
        """
        configured = self.settings.checkpoint_dir
        if configured is not None:
            return configured
        if self.store is not None and hasattr(self.store, "path"):
            return self.store.path
        return None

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
            if end_of_epoch:
                self.algorithm.after_validation(loss)
        return loss, metrics

    def _log_epoch(
        self,
        store: Store,
        train_loss: Optional[float],
        val_loss: Optional[float],
        train_metrics: dict,
        val_metrics: dict,
    ) -> None:
        """Build and append one training-log row to the cox store.

        Lazily initializes the logs table on the first call so that
        model-specific metric columns are included in the schema.

        Args:
            store: Cox store for experiment logging.
            train_loss: Average training loss for the epoch.
            val_loss: Average validation loss, or None if unavailable.
            train_metrics: Model-reported train metrics for this epoch.
            val_metrics: Model-reported validation metrics for this epoch.
        """
        self._init_logs_table(store, train_metrics, val_metrics)
        row: dict = {
            "epoch": self.epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "time": time() - self.t_start,
        }
        row.update({f"train_{k}": float(v) for k, v in train_metrics.items()})
        row.update({f"val_{k}": float(v) for k, v in val_metrics.items()})
        store[constants.LOGS_TABLE].append_row(row)

    def _init_logs_table(
        self,
        store: Store,
        train_metrics: dict,
        val_metrics: dict,
    ) -> None:
        """Create the training logs table with model-specific metric columns.

        Called lazily before the first row is inserted so that the full
        set of metric keys is known.  No-op if the table already exists.

        Args:
            store: Cox store for experiment logging.
            train_metrics: Metrics dict from the current training epoch.
            val_metrics: Metrics dict from the current validation epoch.
        """
        if self._store_logs_ready:
            return
        schema = {
            "epoch": int,
            "train_loss": float,
            "val_loss": float,
            "time": float,
        }
        schema.update({f"train_{k}": float for k in train_metrics})
        schema.update({f"val_{k}": float for k in val_metrics})
        store.add_table(constants.LOGS_TABLE, schema)
        self._store_logs_ready = True

    def _save_periodic_checkpoint(self) -> None:
        """Write a full training checkpoint to disk for resumability.

        Saves model weights, optimizer state, scheduler state, epoch
        counter, and the model's generator state.  Written to
        ``checkpoint_dir`` (or ``store.path``) as ``CKPT_NAME_LATEST``.
        """
        ckpt_dir = self._resolve_checkpoint_dir()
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
            algorithm=type(self.algorithm).__name__,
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
            stop_reason=self.stop_reason,
            seconds=time() - self.t_start,
            metrics=dict(self.algorithm.run_metrics()),
            updates=dict(self._updates),
            model_stop_reason=self.model_stop_reason,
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

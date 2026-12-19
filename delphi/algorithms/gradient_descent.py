# Author: pstefanou12@
"""Gradient updates with closures or accumulation and mixed precision."""

from collections.abc import Callable
import math
from typing import Optional

import torch as ch
import torch.optim.lr_scheduler

from delphi.algorithms import base, convergence
from delphi.base.errors import InvalidArgumentValueError
import delphi.delphi
from delphi.optim import newton
import delphi.training


class GradientDescent(base.Algorithm):
    """Train a differentiable objective with one optimizer per stage.

    Attributes:
        optimizer: The stage's numerical update rule.
        schedule: Optional learning rate schedule for committed updates.
        scaler: Gradient scaler for mixed precision, when enabled.
    """

    def __init__(self, stage: delphi.training.Stage, model: delphi.delphi.DelphiModel):
        """Create the optimizer and accumulation state before the first batch.

        Args:
            stage: Objective, configuration and optional checkpoint.
            model: Model providing the scalar loss and parameter groups.
        """
        super().__init__(stage, model)
        self._accum_step = 0
        self.scaler = ch.cuda.amp.GradScaler() if self.hp.use_amp else None
        _, self.schedule = model.make_optimizer_and_schedule(
            stage.checkpoint, warm_start=stage.warm_start, hp=self.hp
        )
        model.validate_before_training()
        self.optimizer = model.required_optimizer
        self._tolerance: Optional[Callable[[], float]] = None
        if isinstance(self.optimizer, newton.Newton):
            threshold = getattr(self.hp.optimizer, "tolerance", None)
            if threshold is None:
                self._tolerance = model.decrement_tolerance
            else:
                self._tolerance = lambda: threshold

    def step(self, batch: object) -> delphi.training.StepResult:
        """Run one training batch and report only committed optimizer steps.

        Args:
            batch: Observations passed to the model's loss.

        Returns:
            Detached loss, update count and any convergence decision.

        Raises:
            InvalidArgumentValueError: For missing data or an invalid tolerance.
        """
        if batch is None:
            raise InvalidArgumentValueError(
                "Gradient descent requires a training batch."
            )
        self.model.prepare_batch(batch)
        # Capture before the step. Its measurements may change the next budget.
        tolerance = self._tolerance() if self._tolerance is not None else None
        if tolerance is not None and (not math.isfinite(tolerance) or tolerance < 0):
            raise InvalidArgumentValueError("Invalid decrement tolerance.")
        if self.scaler is not None or self.hp.accumulate_grad_batches > 1:
            loss, updated = self._accumulate(batch)
        else:
            # PyTorch types closures as returning float. Delphi returns a scalar tensor.
            loss = self.optimizer.step(self._closure(batch))  # type: ignore[assignment, arg-type]
            updated = True
        if (
            updated
            and self.schedule is not None
            and not isinstance(
                self.schedule, torch.optim.lr_scheduler.ReduceLROnPlateau
            )
        ):
            self.schedule.step()
        reason = None
        metrics = self.model.batch_metrics()
        if (
            updated
            and isinstance(self.optimizer, newton.Newton)
            and tolerance is not None
        ):
            diagnostics = self.optimizer.diagnostics
            if diagnostics is None:
                raise InvalidArgumentValueError(
                    "Newton returned a step without diagnostics."
                )
            decision = convergence.check_decrement(diagnostics, tolerance)
            metrics = {**metrics, "decrement_squared": decision.value}
            if decision.converged:
                reason = decision
        return delphi.training.StepResult(
            loss=loss.detach(),
            metrics=metrics,
            updates={"optimizer": int(updated)},
            stop_reason=reason,
        )

    def after_validation(self, loss: float) -> None:
        """Advance a metric-based scheduler once per validated epoch.

        Args:
            loss: Mean loss across the validation batches.
        """
        if isinstance(self.schedule, torch.optim.lr_scheduler.ReduceLROnPlateau):
            self.schedule.step(loss)

    def _clip(self) -> None:
        limit = self.hp.max_grad_norm
        if limit is not None:
            ch.nn.utils.clip_grad_norm_(self.model.parameters(), limit)

    def _closure(self, batch: object) -> Callable[[], ch.Tensor]:
        """Recompute gradients at the current iterate on each evaluation."""

        def closure() -> ch.Tensor:
            self.optimizer.zero_grad()
            loss = self.model.loss(batch, self.stage.criterion)
            loss.backward()
            self._clip()
            return loss

        return closure

    def _accumulate(self, batch: object) -> tuple[ch.Tensor, bool]:
        """Return the batch loss and whether the optimizer actually stepped."""
        if self._accum_step == 0:
            self.optimizer.zero_grad()
        if self.scaler is None:
            loss = self.model.loss(batch, self.stage.criterion)
            (loss / self.hp.accumulate_grad_batches).backward()
        else:
            with ch.autocast(device_type=ch.device(self.hp.device).type):
                loss = self.model.loss(batch, self.stage.criterion)
            self.scaler.scale(loss / self.hp.accumulate_grad_batches).backward()
        self._accum_step += 1
        if self._accum_step < self.hp.accumulate_grad_batches:
            return loss, False
        self._accum_step = 0
        if self.scaler is None:
            self._clip()
            self.optimizer.step()
            return loss, True
        self.scaler.unscale_(self.optimizer)
        self._clip()
        scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        # GradScaler skips the update and reduces its scale on overflow.
        return loss, self.scaler.get_scale() >= scale

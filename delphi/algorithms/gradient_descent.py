# Author: pstefanou12@
"""Optimizer-driven steps shared by SGD, Adam and closure-based solvers."""

from typing import TYPE_CHECKING, Optional

import torch as ch
import torch.optim.lr_scheduler

from delphi.algorithms import base
from delphi.base import errors
from delphi.optim import newton

if TYPE_CHECKING:
    import delphi.trainer


class GradientDescent(base.Algorithm):
    """Execute one batch, advancing the schedule only after a real update."""

    def setup(self, stage: "delphi.trainer.Stage", checkpoint: Optional[dict]) -> None:
        self._criterion = stage.criterion
        self._accum_step = 0
        hp = self.model.hyperparameters
        self.scaler = ch.cuda.amp.GradScaler() if hp.use_amp else None
        optimizer, _ = self.model.make_optimizer_and_schedule(
            checkpoint, warm_start=stage.warm_start
        )
        if (hp.use_amp or hp.accumulate_grad_batches > 1) and isinstance(
            optimizer, (torch.optim.LBFGS, newton.Newton)
        ):
            raise errors.InvalidArgumentValueError(
                "Newton and LBFGS require a closure on every step. "
                "Disable AMP and set accumulate_grad_batches=1."
            )

    def step(self, batch) -> base.StepResult:
        # Dependent regression updates its sufficient statistics once per
        # batch, even when an optimizer evaluates the closure several times.
        custom = self.model.train_batch(batch)
        if custom is not None:
            return base.model_step_result(custom)
        if batch is None:
            raise errors.InvalidArgumentValueError(
                "Training without a loader requires a batch-generating algorithm."
            )
        hp = self.model.hyperparameters
        if self.scaler is not None or hp.accumulate_grad_batches > 1:
            loss, updated = self._accumulate(batch)
        else:
            loss = self.model.required_optimizer.step(self.make_closure(batch))
            updated = True
        schedule = self.model.schedule
        if (
            updated
            and schedule is not None
            and not isinstance(schedule, torch.optim.lr_scheduler.ReduceLROnPlateau)
        ):
            schedule.step()
        return base.StepResult(loss=loss.detach(), updates={"optimizer": int(updated)})

    def _loss(self, batch) -> ch.Tensor:
        args = () if self._criterion is None else (self._criterion,)
        loss = self.model.compute_loss(batch, *args)
        return loss.sum() + self.model.regularize(batch)

    def _clip(self) -> None:
        limit = self.model.hyperparameters.max_grad_norm
        if limit is not None:
            ch.nn.utils.clip_grad_norm_(self.model.parameters(), limit)

    def make_closure(self, batch):
        """Recompute gradients at the current iterate for each evaluation."""

        def closure():
            self.model.required_optimizer.zero_grad()
            loss = self._loss(batch)
            loss.backward()
            self._clip()
            return loss

        return closure

    def _accumulate(self, batch) -> tuple[ch.Tensor, bool]:
        """Return the batch loss and whether the optimizer actually stepped."""
        optimizer = self.model.required_optimizer
        hp = self.model.hyperparameters
        accum = hp.accumulate_grad_batches
        if self._accum_step == 0:
            optimizer.zero_grad()
        if self.scaler is None:
            loss = self._loss(batch)
            (loss / accum).backward()
        else:
            with ch.autocast(device_type=ch.device(hp.device).type):
                loss = self._loss(batch)
            self.scaler.scale(loss / accum).backward()
        self._accum_step += 1
        if self._accum_step < accum:
            return loss, False
        self._accum_step = 0
        if self.scaler is None:
            self._clip()
            optimizer.step()
            return loss, True
        self.scaler.unscale_(optimizer)
        self._clip()
        scale = self.scaler.get_scale()
        self.scaler.step(optimizer)
        self.scaler.update()
        # GradScaler skips the update and reduces its scale on overflow.
        return loss, self.scaler.get_scale() >= scale

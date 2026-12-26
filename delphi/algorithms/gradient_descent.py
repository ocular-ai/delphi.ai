# Author: pstefanou12@
"""Gradient updates with closures or accumulation and mixed precision."""

from collections.abc import Callable
import copy
from typing import Optional
import warnings

import torch as ch
from torch import optim
from torch.nn import utils

from delphi import delphi, training
from delphi.algorithms import base, convergence, phases, projector
from delphi.base import errors
from delphi.configs import optimizers as optimizers_configs
from delphi.configs import stopping
from delphi.configs.models import psgd


class GradientDescent(base.Algorithm):
    """Train a differentiable objective with one optimizer per stage.

    A config that selects a projection set adds a ``Projector``, applied
    after the model's domain hook on every committed update.

    Attributes:
        optimizer: The stage's numerical update rule.
        projector: The stage's projection, or None.
        schedule: Optional learning rate schedule for committed updates.
        scaler: Gradient scaler for mixed precision, when enabled.
    """

    def __init__(self, stage: training.Stage, model: delphi.DelphiModel):
        """Create the optimizer and accumulation state before the first batch.

        Args:
            stage: Objective, configuration and optional checkpoint.
            model: Model providing the scalar loss and parameter groups.
        """
        self.projector = projector.Projector.select(stage, model)
        if self.projector is not None:
            self.projector.start()
        super().__init__(stage, model)
        self._accum_step = 0
        self.scaler = ch.cuda.amp.GradScaler() if self.hp.use_amp else None
        optimizer, self.schedule = model.make_optimizer_and_schedule(
            warm_start=stage.warm_start, hp=self.hp
        )
        model.validate_before_training()
        if optimizer is None:
            raise RuntimeError("GradientDescent needs the model's main optimizer.")
        self.optimizer: optim.Optimizer = optimizer
        # The model restores its mathematical domain first. Optimizer hooks
        # run once per actual step, including direct calls to optimizer.step.
        if self.projector is not None:
            self.projector.attach(self.optimizer)
        self.criteria = self._build_criteria()

    def step(self, batch: object) -> training.StepResult:
        """Run one training batch and report only committed optimizer steps.

        Args:
            batch: Observations passed to the model's loss.

        Returns:
            Detached loss, update count and any convergence decision.

        Raises:
            InvalidArgumentValueError: For missing data or an invalid tolerance.
        """
        if batch is None:
            raise errors.InvalidArgumentValueError(
                "Gradient descent requires a training batch."
            )
        self.model.prepare_batch(batch)
        for criterion in self.criteria:
            begin = getattr(criterion, "begin_step", None)
            if begin is not None:
                begin()
        if self.scaler is not None or self.hp.accumulate_grad_batches > 1:
            loss, updated = self._accumulate(batch)
        else:
            # PyTorch types closures as returning float. Delphi returns a scalar tensor.
            loss = self.optimizer.step(self._closure(batch))  # type: ignore[assignment, arg-type]
            updated = True
        metrics = self.model.batch_metrics()
        stopped = None
        if updated:
            exported = self._exported_metrics()
            metrics = {**metrics, **exported}
            stopped = self._check(loss, exported)
        return training.StepResult(
            loss=loss.detach(),
            metrics=metrics,
            updates={"optimizer": int(updated)},
            stop_reason=stopped,
        )

    def _build_criteria(self) -> list[convergence.Criterion]:
        """Return the stage's criteria, checking their metrics are exported."""
        section = self.hp.optimizer_sections.get(optimizers_configs.MAIN_ROLE)
        tolerance = getattr(section, "tolerance", None)
        specs = self.hp.stop
        entry = None
        if section is not None:
            entry = self.model._optimizer_entry(section.name)  # pylint: disable=protected-access
        if specs is None:
            specs = self._default_specs(entry)
        if (
            self.hp.early_stopping
            and not specs
            and self.hp.loss_tol is None
            and self.hp.patience is None
        ):
            warnings.warn(
                "early_stopping has no test to run, so only the budget ends "
                "this run; set grad_tol, loss_tol, patience or stop.",
                stacklevel=2,
            )
        criteria = [
            convergence.build(spec, tolerance, self.model.decrement_tolerance)
            for spec in specs
        ]
        available = {"grad_norm", "loss", *getattr(self.optimizer, "metric_names", ())}
        available.update(entry.metrics if entry is not None else ())
        for criterion in criteria:
            missing = set(criterion.requires) - available
            if missing:
                raise errors.InvalidArgumentValueError(
                    f"{type(criterion).__name__} reads {sorted(missing)}, which "
                    f"the {type(self.optimizer).__name__} optimizer does not export."
                )
        return criteria

    def _default_specs(self, entry) -> list:
        """Return the optimizer's default criteria that this config enables."""
        specs: list = []
        for name in entry.stop if entry is not None else ():
            if name == "decrement":
                specs.append(stopping.DecrementSpec())
            elif not self.hp.early_stopping:
                continue
            elif name == "gradient_norm":
                if self.hp.grad_tol > 0:
                    specs.append(
                        stopping.GradientNormSpec(
                            tol=self.hp.grad_tol, window=self.hp.grad_tol_window
                        )
                    )
            elif name == "loss_change":
                specs.append(stopping.LossChangeSpec())
            else:
                raise errors.InvalidArgumentValueError(
                    f"Unknown stopping criterion {name!r}."
                )
        return specs

    def _exported_metrics(self) -> dict[str, float]:
        """Return what the optimizer measured in its last update."""
        export = getattr(self.optimizer, "step_metrics", None)
        return dict(export()) if export is not None else {}

    def _check(
        self, loss: ch.Tensor, exported: dict[str, float]
    ) -> Optional[convergence.Convergence]:
        """Return the first criterion met by the update, after showing all."""
        needed = {name for criterion in self.criteria for name in criterion.requires}
        measured = dict(exported)
        if "grad_norm" in needed:
            measured["grad_norm"] = self._grad_norm()
        if "loss" in needed:
            measured["loss"] = float(loss.detach())
        results = [criterion.check(measured) for criterion in self.criteria]
        return next((met for met in results if met is not None), None)

    def _grad_norm(self) -> float:
        """Return the global L2 norm of the current gradients."""
        norms = [
            param.grad.detach().norm()
            for param in self.model.parameters()
            if param.requires_grad and param.grad is not None
        ]
        return float(ch.stack(norms).norm()) if norms else 0.0

    def state_dict(self) -> dict:
        """Return the scaler, the criteria's and the projector's running state."""
        return {
            "scaler": None if self.scaler is None else self.scaler.state_dict(),
            "criteria": [
                {
                    name: copy.deepcopy(value)
                    for name, value in vars(criterion).items()
                    if name.startswith("_")
                    and name != "_pending"
                    and not callable(value)
                }
                for criterion in self.criteria
            ],
            "projector": (
                None if self.projector is None else self.projector.state_dict()
            ),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore the scaler, the criteria's and the projector's running state."""
        if self.scaler is not None and state.get("scaler") is not None:
            self.scaler.load_state_dict(state["scaler"])
        for criterion, saved in zip(
            self.criteria, state.get("criteria", ()), strict=True
        ):
            vars(criterion).update(copy.deepcopy(saved))
        if self.projector is not None and state.get("projector") is not None:
            self.projector.load_state_dict(state["projector"])

    def at_boundary(self) -> bool:
        """Return whether no gradient is accumulating toward an update."""
        return self._accum_step == 0

    def _clip(self) -> None:
        limit = self.hp.max_grad_norm
        if limit is not None:
            utils.clip_grad_norm_(self.model.parameters(), limit)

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

    def describe(self, policy: Optional[phases.PhasePolicy] = None) -> str:
        """Name the update rule, projector and phase policy that ran."""
        parts = [f"GradientDescent[{type(self.optimizer).__name__.lower()}]"]
        if self.projector is not None:
            parts.append(f"Projector({self.projector.kind})")
        if policy is not None:
            parts.append(policy.name)
        return " + ".join(parts)

    @classmethod
    def summary_rows(cls, procedure: training.ProcedureResult) -> list[tuple[str, str]]:
        """Report the projections across the phases, when the config has any."""
        if "projections" not in procedure.final.metrics:
            return []
        if not procedure.final.metrics["projection_enabled"]:
            return [("projections", "disabled")]
        count = sum(procedure.series("projections"))
        mean = sum(procedure.series("projection_distance")) / max(count, 1)
        updates = sum(run.updates.get("optimizer", 0) for run in procedure.phases)
        share = 100.0 * count / max(updates, 1)
        return [
            ("projections", f"{count} ({share:.1f}% of steps), mean move {mean:.4f}")
        ]

    def run_metrics(self) -> dict:
        """Add the projector's counts for a config with projection fields."""
        metrics = super().run_metrics()
        if self.projector is not None:
            return {**metrics, **self.projector.metrics()}
        if isinstance(self.hp, psgd.PSGDModelConfig):
            return {
                **metrics,
                "radius": getattr(self.model, "radius", None),
                "projection_enabled": False,
                "projections": 0,
                "projection_distance": 0.0,
            }
        return metrics

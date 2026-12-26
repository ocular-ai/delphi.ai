# Author: pstefanou12@
"""The built-in optimizers and schedulers a config selects by name.

``DelphiModel.register_optimizer`` adds an ``OptimizerEntry`` of its own.
"""

from collections.abc import Callable
import dataclasses
from typing import Optional

from torch import optim
from torch.optim import lr_scheduler

from delphi.configs import optimizers, schedulers
from delphi.optim import newton
from delphi.optim.lr_scheduler import fisher, inverse_time
from delphi.utils import constants


@dataclasses.dataclass(frozen=True)
class OptimizerEntry:
    """A selectable optimizer: its factory, config schema and stopping tests.

    Attributes:
        factory: ``(model, params, config)`` when ``schema`` is set, else
            ``(model, params)``; returns the optimizer.
        schema: The method's config class; None for a factory that takes
            no config.
        stop: Names of the default stopping criteria.
        metrics: Names of the measurements the optimizer exports each update,
            beyond the algorithm's ``grad_norm`` and ``loss``. A criterion
            reading another name fails before training.
    """

    factory: Callable
    schema: Optional[type[optimizers.OptimizerConfig]] = None
    stop: tuple[str, ...] = ()
    metrics: tuple[str, ...] = ()


def _torch_factory(target: type) -> Callable:
    """Return the factory of a torch optimizer built from its section."""

    def factory(model, params, config):  # pylint: disable=unused-argument
        return target(params, **config.kwargs())

    return factory


def _newton_factory(model, params, config):
    """Build Newton on the model's curvature."""
    return newton.Newton(params, model.optimizer_hessian(), **config.kwargs())


OPTIMIZERS: dict[str, OptimizerEntry] = {
    constants.OptimizerType.SGD: OptimizerEntry(
        _torch_factory(optim.SGD),
        optimizers.SGDConfig,
        ("gradient_norm",),
    ),
    constants.OptimizerType.ADAM: OptimizerEntry(
        _torch_factory(optim.Adam),
        optimizers.AdamConfig,
        ("gradient_norm",),
    ),
    constants.OptimizerType.ADAMW: OptimizerEntry(
        _torch_factory(optim.AdamW),
        optimizers.AdamWConfig,
        ("gradient_norm",),
    ),
    constants.OptimizerType.LBFGS: OptimizerEntry(
        _torch_factory(optim.LBFGS),
        optimizers.LBFGSConfig,
        ("loss_change",),
    ),
    constants.OptimizerType.NEWTON: OptimizerEntry(
        _newton_factory,
        optimizers.NewtonConfig,
        ("decrement",),
        newton.Newton.metric_names,
    ),
}
# Each torch class paired with the class of its section.
SCHEDULERS: dict[
    constants.SchedulerType, tuple[type, type[schedulers.SchedulerConfig]]
] = {
    constants.SchedulerType.STEP: (
        lr_scheduler.StepLR,
        schedulers.StepLRConfig,
    ),
    constants.SchedulerType.MULTI_STEP: (
        lr_scheduler.MultiStepLR,
        schedulers.MultiStepLRConfig,
    ),
    constants.SchedulerType.EXPONENTIAL: (
        lr_scheduler.ExponentialLR,
        schedulers.ExponentialLRConfig,
    ),
    constants.SchedulerType.COSINE: (
        lr_scheduler.CosineAnnealingLR,
        schedulers.CosineLRConfig,
    ),
    constants.SchedulerType.LINEAR: (
        lr_scheduler.LinearLR,
        schedulers.LinearLRConfig,
    ),
    constants.SchedulerType.CYCLIC: (
        lr_scheduler.CyclicLR,
        schedulers.CyclicLRConfig,
    ),
    constants.SchedulerType.REDUCE_ON_PLATEAU: (
        lr_scheduler.ReduceLROnPlateau,
        schedulers.PlateauLRConfig,
    ),
    constants.SchedulerType.INVERSE_TIME: (
        inverse_time.InverseTimeLR,
        schedulers.InverseTimeLRConfig,
    ),
    constants.SchedulerType.FISHER: (
        fisher.FisherLR,
        schedulers.FisherLRConfig,
    ),
}

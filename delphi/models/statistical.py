# Author: pstefanou12@
"""Statistical models: delphi models whose estimates come from their fit.

A statistical model is fit by the trainer and may then polish that fit with
Newton steps, which neural networks, lacking a tractable Hessian, cannot.
"""

from collections.abc import Callable
from typing import Generic, Optional, TypeVar

import torch as ch

from delphi.configs import base
from delphi.configs.models import statistical
from delphi.delphi import DelphiModel
import delphi.trainer

_StatisticalConfigT = TypeVar(
    "_StatisticalConfigT", bound=statistical.StatisticalModelConfig
)


class StatisticalModel(DelphiModel[_StatisticalConfigT], Generic[_StatisticalConfigT]):
    """A delphi model fit by the trainer, then optionally polished.

    A model setting ``newton_steps`` trains one parameter tensor and supplies
    ``hessian``. Its estimates come from ``final_run``.
    """

    def __init__(
        self,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize the model.

        Args:
            hyperparameters: Hyperparameter dict, validated by the subclass
                ``defaults`` config.
            generator: The source of the model's randomness; see
                ``DelphiModel``.
        """
        super().__init__(hyperparameters=hyperparameters, generator=generator)

    def hessian(self, theta: Optional[ch.Tensor] = None) -> ch.Tensor:
        """Return the Hessian of the criterion at theta.

        Raises:
            NotImplementedError: Unless a subclass supplies it.
        """
        raise NotImplementedError(f"{type(self).__name__} has no hessian().")

    def _newton_hessian(
        self, params: list[dict], warm_start: bool
    ) -> Callable[[ch.Tensor], ch.Tensor]:
        """Refuse a model that inherits ``hessian`` without supplying one."""
        if not warm_start and type(self).hessian is StatisticalModel.hessian:
            raise ValueError(
                f"{type(self).__name__} has no hessian(), which the newton "
                "optimizer needs."
            )
        return super()._newton_hessian(params, warm_start)

    @property
    def final_run(self) -> delphi.trainer.RunResult:
        """The run the estimates come from: the polish's, else the last phase's.

        Raises:
            RuntimeError: If the model has not been fit.
        """
        if self.procedure is None:
            raise RuntimeError(f"{type(self).__name__} has not been fit.")
        return self.procedure.final

    def polish_config(self) -> Optional[statistical.StatisticalModelConfig]:
        """Return the polish's config when ``newton_steps`` is set, else None.

        Raises:
            ValueError: If the model trains more than one parameter tensor.
        """
        if self.hyperparameters.newton_steps == 0:
            return None
        params = [p for p in self.parameters() if p.requires_grad]
        if len(params) != 1:
            raise ValueError(
                f"the polish steps one parameter tensor; {self} trains {len(params)}."
            )
        return self.hyperparameters.polish_overlay()

    def pre_polish_hook(self, result: delphi.trainer.RunResult) -> None:
        """Start the polish from the last phase's averaged iterate."""
        start = result.avg_params
        if start is None:
            return
        (param,) = [p for p in self.parameters() if p.requires_grad]
        with ch.no_grad():
            param.copy_(start.reshape(param.shape))

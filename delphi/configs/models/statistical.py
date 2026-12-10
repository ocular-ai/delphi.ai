# Author: pstefanou12@
"""Configuration models for statistical models and their Newton steps."""

import math

import pydantic

from delphi.configs.base import DelphiConfig


class NewtonRefinementConfig(pydantic.BaseModel):
    """Configuration of the Newton steps that polish a fitted estimate.

    Setting ``newton_steps`` enables them, as the procedure's last stage.
    From the fit's averaged iterate, each step is ``theta - H^-1 grad`` on
    the full sample, by the newton optimizer with the model's ``hessian``,
    which moves the estimate to the sample's MLE: the k-step Newton
    estimator, not a further fit on new data. See
    ``StatisticalModel.polish_config``.

    Attributes:
        newton_steps: Newton steps; 0 skips the stage.
        newton_avg_burn_in: Fraction of the steps left out of the average,
            which cancels the Monte Carlo noise in a sampled gradient.
        newton_damped: Shrink each step by ``1 / (1 + delta)``, for delta
            the Newton decrement ``sqrt(grad^T H^-1 grad)``: Nesterov's
            damped Newton, which converges from a start where full steps
            overshoot.
    """

    newton_steps: int = pydantic.Field(default=0, ge=0)
    newton_avg_burn_in: float = pydantic.Field(default=0.5, ge=0.0, lt=1.0)
    newton_damped: bool = False


class StatisticalModelConfig(DelphiConfig, NewtonRefinementConfig):
    """Base config of the statistical models, which may polish their fit."""

    def polish_overlay(self) -> "StatisticalModelConfig":
        """Return this config as the polish stage's: unit Newton steps.

        Returns:
            A copy that takes ``newton_steps`` Newton steps, each damped
            when ``newton_damped`` is set and full otherwise.
        """
        return self.model_copy(
            update={
                "optimizer": "newton",
                "lr": 1.0,
                "newton_damping_threshold": 0.0 if self.newton_damped else math.inf,
                "scheduler": None,
                "max_grad_norm": None,
                "epochs": None,
                "iterations": self.newton_steps,
                "avg_burn_in": self.newton_avg_burn_in,
                "max_phases": 1,
                "warm_start_iterations": None,
                "warm_start_epochs": None,
            }
        )

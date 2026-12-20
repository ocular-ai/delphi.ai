# Author: pstefanou12@
"""Bind a model to a learning procedure before entering the trainer."""

from typing import Optional, cast

from delphi.algorithms import base, gradient_descent, phases
from delphi.base.errors import InvalidArgumentValueError
from delphi.configs import base as configs
import delphi.delphi
import delphi.training
from delphi.utils import constants


class TrainingPlan:
    """Resolved inputs to one training procedure.

    Attributes:
        model: Problem to train.
        algorithm: Update class instantiated once per stage; by default
            ``GradientDescent`` with the projector the config selects.
        main: Settings for regular phases.
        warm_start: Optional preliminary stage with its own bound objective.
    """

    def __init__(
        self,
        model: delphi.delphi.DelphiModel,
        *,
        config: Optional[configs.DelphiConfig] = None,
        algorithm: Optional[type[base.Algorithm]] = None,
    ):
        """Resolve stage settings without replacing the model's config.

        Args:
            model: Estimator with validated defaults.
            config: Explicit procedure override for a nested fit or refinement.
            algorithm: Custom implementation overriding the configured class.

        Raises:
            InvalidArgumentValueError: For missing or conflicting budgets or
                a warm start without an objective.
        """
        self.model = model
        self.main: configs.DelphiConfig = (
            config if config is not None else model.hyperparameters
        ).model_copy()
        if self.main.iterations is None and self.main.epochs is None:
            raise InvalidArgumentValueError("Set an iterations or epochs budget.")
        if self.main.iterations is not None and self.main.epochs is not None:
            raise InvalidArgumentValueError("Choose one budget, iterations or epochs.")
        self.algorithm = algorithm or (
            base.Algorithm if model.owns_updates else gradient_descent.GradientDescent
        )
        self.warm_start: Optional[delphi.training.Stage] = None
        if (
            self.main.warm_start_iterations is not None
            or self.main.warm_start_epochs is not None
        ):
            if model.warm_start_criterion is None:
                raise InvalidArgumentValueError(
                    "Set warm_start_criterion before requesting a warm start."
                )
            self.warm_start = delphi.training.Stage(
                name="warm start",
                config=cast(configs.DelphiConfig, self.main.warm_start_overlay()),
                criterion=model.warm_start_criterion,
                warm_start=True,
            )

    def phase_policy(self) -> phases.PhasePolicy:
        """Return a fresh phase policy for one procedure.

        Returns:
            The policy the main config's ``phases`` section selects.
        """
        return phases.from_config(self.main, self.model)

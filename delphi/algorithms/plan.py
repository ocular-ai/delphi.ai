# Author: pstefanou12@
"""Bind a model to a learning procedure before entering the trainer."""

from typing import Optional, cast

from delphi import delphi, training
from delphi.algorithms import base, gradient_descent, phases
from delphi.base import errors
from delphi.configs import base as configs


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
        model: delphi.DelphiModel,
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
        self.model: delphi.DelphiModel = model
        self.main: configs.DelphiConfig = (
            config if config is not None else model.hp
        ).model_copy()
        model.adopt_registered_schemas(self.main)
        if self.main.iterations is None and self.main.epochs is None:
            raise errors.InvalidArgumentValueError(
                "Set an iterations or epochs budget."
            )
        if self.main.iterations is not None and self.main.epochs is not None:
            raise errors.InvalidArgumentValueError(
                "Choose one budget, iterations or epochs."
            )
        self.algorithm: type[base.Algorithm] = algorithm or (
            base.Algorithm if model.owns_updates else gradient_descent.GradientDescent
        )
        self.warm_start: Optional[training.Stage] = None
        if (
            self.main.warm_start_iterations is not None
            or self.main.warm_start_epochs is not None
        ):
            if model.warm_start_criterion is None:
                raise errors.InvalidArgumentValueError(
                    "Set warm_start_criterion before requesting a warm start."
                )
            self.warm_start = training.Stage(
                config=cast(configs.DelphiConfig, self.main.warm_start_overlay()),
                criterion=model.warm_start_criterion,
                warm_start=True,
            )

    def phase_policy(self) -> phases.PhasePolicy:
        """Return a fresh phase policy for one procedure.

        Returns:
            The policy the model makes from the main config.
        """
        return self.model.make_phase_policy(self.main)

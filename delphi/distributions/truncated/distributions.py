# Author: pstefanou12@
"""Parent class for all distribution models."""

from typing import Generic, Optional

import torch as ch

from delphi.configs import base
from delphi.delphi import DelphiModel


class Distribution(DelphiModel[base.ConfigT], Generic[base.ConfigT]):  # pylint: disable=abstract-method
    """Parent class for distribution models."""

    def __init__(
        self,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize the distribution model.

        Args:
            hyperparameters: Hyperparameter dict, validated via the subclass
                defaults config.
            generator: The source of the model's randomness; see
                ``DelphiModel``.
        """
        super().__init__(hyperparameters=hyperparameters, generator=generator)

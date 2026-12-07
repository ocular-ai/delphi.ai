# Author: pstefanou12@
"""Truncated inverse Wishart distribution."""

from collections.abc import Callable
from typing import Optional

import torch as ch
import torch.nn

from delphi.configs import base
from delphi.configs.distributions.truncated import gamma_unknown_concentration
from delphi.distributions.truncated import (
    truncated_exponential_family_distributions,
    truncated_wishart,
)
from delphi.probability.exponential_family import inverse_wishart
from delphi.utils import helpers


class TruncatedInverseWishart(
    truncated_exponential_family_distributions.TruncatedExponentialFamilyDistribution
):
    """Model for truncated inverse Wishart distributions, df and scale unknown.

    Samples are rows of ``vech(X)``, so ``dims`` is the row width
    ``size * (size + 1) / 2`` for matrices of side ``size``.
    """

    family = inverse_wishart.InverseWishart
    # The Wishart's statistic of X^{-1}, so it couples as the Wishart's does.
    defaults = gamma_unknown_concentration.TruncatedGammaUnknownConcentrationConfig
    estimate_suffixes = ("df_", "scale_")
    # Every statistic shares the log determinant, so the Hessian is dense.
    independent_coordinates = False

    def __init__(
        self,
        phi: Optional[Callable],
        alpha: Optional[float] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize TruncatedInverseWishart.

        Args:
            phi: Truncation set oracle, over vech rows; None learns it from
                the sample.
            alpha: Survival probability lower bound.
            hyperparameters: Config overrides, as a mapping or a config.
            generator: The source of the fit's randomness; None draws
                from torch's default generator.
        """
        super().__init__(
            phi, alpha, hyperparameters=hyperparameters, generator=generator
        )

    @property
    def size(self) -> int:
        """Side of the sampled matrices, read from the vech rows' width."""
        return helpers.vech_side(self.dims)

    def _calc_emp_model(self):
        """Start at the Wishart's rough start on ``X^{-1}``, then warm start."""
        dataset_s = self.train_loader_.dataset.S
        inverses = helpers.vech(ch.linalg.inv(helpers.unvech(dataset_s, self.size)))  # pylint: disable=not-callable
        canonical = truncated_wishart.rough_start(inverses, self.size)
        scale = ch.linalg.inv(helpers.unvech(canonical[1:], self.size))  # pylint: disable=not-callable
        self.emp_theta = inverse_wishart.InverseWishart.to_natural(
            ch.cat([canonical[:1], helpers.vech(scale)])
        )
        self.register_parameter("theta", torch.nn.Parameter(self.emp_theta.clone()))

    def _constraints(self, theta):
        """Keep df above ``size - 1`` and the matrix part negative definite."""
        values, vectors = ch.linalg.eigh(helpers.unvech(theta[1:], self.size))  # pylint: disable=not-callable
        matrix = vectors @ ch.diag_embed(values.clamp(max=-1e-6)) @ vectors.mT
        return ch.cat([theta[:1].clamp(min=self.size + 1e-6), helpers.vech(matrix)])

    def _canonical(self, theta: ch.Tensor) -> tuple[ch.Tensor, ch.Tensor]:
        """Split theta's canonical form into df and the scale matrix."""
        canonical = inverse_wishart.InverseWishart.to_canonical(theta)
        return canonical[0], helpers.unvech(canonical[1:], self.size)

    def __str__(self):
        """Return a human-readable name for this distribution."""
        return "truncated inverse wishart distribution"

# Author: pstefanou12@
"""The model of an unknown log-density that ``TruncatedPDF`` fits.

A ``LogDensity`` turns a parameter vector into a distribution on the unit box
and supplies the sufficient statistic its likelihood depends on. The
polynomial of ``polynomial_density`` is the one implemented.
"""

import abc

import torch as ch
import torch.distributions
from typing_extensions import Self


class LogDensity(abc.ABC):
    """A parametric model of a log-density ``f`` on ``[0, 1]^dims``."""

    @abc.abstractmethod
    def num_parameters(self, dims: int) -> int:
        """Return the length of the parameter vector in ``dims`` dimensions."""

    @abc.abstractmethod
    def adapt(self, samples: ch.Tensor) -> Self:
        """Return the model with any data-dependent setup done for samples.

        Args:
            samples: The observed samples, shaped (n, dims).
        """

    @abc.abstractmethod
    def statistic(self, x: ch.Tensor) -> ch.Tensor:
        """Return the sufficient statistic at each row of x, shaped (n, k)."""

    @abc.abstractmethod
    def distribution(
        self, theta: ch.Tensor, dims: int, **kwargs
    ) -> torch.distributions.Distribution:
        """Return the distribution with log-density ``f_theta`` on the box."""

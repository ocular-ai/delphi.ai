# Author: pstefanou12@
"""Truncated exponential series: a smooth density extrapolated from a subset.

Daskalakis, Kontonis, Tzamos and Zampetakis (2021) observe samples of a
density ``exp(f)`` on ``[0, 1]^d`` only inside a known set S, and recover it
on the whole box: when f is smooth, the degree-k polynomial p maximizing the
likelihood of the samples conditioned on S makes ``exp(p)`` close to
``exp(f)`` in total variation everywhere, not only on S. That is the MLE of
a truncated exponential family whose sufficient statistics are polynomials,
here the shifted Legendre basis, which spans the same densities as the
paper's monomials.

The paper's degree grows like ``log(1 / eps)`` in one dimension, and like
``d^3 / vol(S)^2`` beyond, with constants that depend on the unknown
smoothness of f, so the degree is the caller's choice. Normalizing and
sampling cost ``exp(O(d))``, so this suits a few dimensions.

Usage::

    from delphi.distributions.truncated import truncated_exponential_series

    model = truncated_exponential_series.TruncatedExponentialSeries(
        phi=lambda x: (x[:, 0] > 0.3) & (x[:, 0] < 0.6), degree=6
    )
    model.fit(samples)  # Rows in [0, 1]^d, all inside S.
    density = model.avg_  # On the whole box.
    density.log_prob(points)
"""

from collections.abc import Callable
import functools
from typing import ClassVar, Optional

import torch as ch
import torch.nn

from delphi.base import papers
from delphi.configs import base
from delphi.configs.distributions.truncated import exponential_series as configs
from delphi.distributions.truncated import truncated_exponential_family_distributions
from delphi.probability.exponential_family import exponential_series


class TruncatedExponentialSeries(
    truncated_exponential_family_distributions.TruncatedExponentialFamilyDistribution
):
    """Fits ``exp(p) / Z`` on the unit box to samples truncated to a set S.

    The fitted distributions, such as ``avg_``, are ``ExponentialSeries``
    on the whole box. Fitting starts at the uniform law, theta = 0, as the
    paper's Algorithm 1 does.

    Attributes:
        degree: Total degree of the fitted log-density.
    """

    references: ClassVar[tuple[papers.Paper, ...]] = (papers.DKTZ21,)
    defaults = configs.TruncatedExponentialSeriesConfig
    estimate_suffixes = ("coefficients_",)
    # Products of Legendre polynomials share coordinates, so T is correlated.
    independent_coordinates = False

    def __init__(
        self,
        phi: Optional[Callable],
        degree: int,
        alpha: Optional[float] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        """Initialize TruncatedExponentialSeries.

        Args:
            phi: Truncation set oracle; None learns it from the sample.
            degree: Total degree of the fitted log-density, at least 1.
            alpha: Survival probability lower bound.
            hyperparameters: Config overrides, as a mapping or a config.
            generator: The source of the fit's randomness; None draws
                from torch's default generator.

        Raises:
            ValueError: If degree is below 1.
        """
        if degree < 1:
            raise ValueError(f"degree must be at least 1; got {degree}.")
        super().__init__(
            phi, alpha, hyperparameters=hyperparameters, generator=generator
        )
        self.degree = degree

    def _build_distribution(self):
        """Bind the degree into the distribution and its statistic."""
        return (
            functools.partial(exponential_series.ExponentialSeries, self.degree),
            functools.partial(
                exponential_series.ExponentialSeries.calc_suff_stat, self.degree
            ),
        )

    def _calc_emp_model(self):
        """Start at the uniform law on the box."""
        statistic = self.train_loader_.dataset.S_grad
        self.emp_theta = statistic.new_zeros(statistic.size(1))
        self.register_parameter("theta", torch.nn.Parameter(self.emp_theta.clone()))

    def _canonical(self, theta: ch.Tensor) -> tuple[ch.Tensor, ...]:
        """Return the coefficients, which are both natural and canonical."""
        return (theta,)

    def __str__(self):
        """Return a human-readable name for this distribution."""
        return "truncated exponential series"

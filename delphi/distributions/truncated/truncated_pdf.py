# Author: pstefanou12@
"""Truncated PDF: a smooth density on the unit box, extrapolated from a set S.

Daskalakis, Kontonis, Tzamos and Zampetakis (2021) observe samples of
``P(f, S)``, the density ``exp(f)`` on ``K = [0, 1]^d`` conditioned on a known
set S, and recover ``P(f, K)``. Their estimator is the MLE polynomial

    p* = argmax_{deg p <= k} E_{x ~ P(f, S)} log P(p, S; x),

and when f is smooth ``P(p*, K)`` is close to ``P(f, K)`` in total variation
on all of K, not only on S. In one dimension the degree they need grows like
``log(1 / eps)``; beyond, like ``d^3 / vol(S)^2``, with constants depending on
the unknown smoothness of f, so the degree is the caller's choice.

The log-density model is pluggable; ``PolynomialLogDensity`` is the
paper's. Its normalizer and sampler cost ``exp(O(d))``, so it suits a few
dimensions.

Usage::

    from delphi.distributions.truncated import truncated_pdf
    from delphi.probability.exponential_family import polynomial_density

    model = truncated_pdf.TruncatedPDF(
        phi=lambda x: (x[:, 0] > 0.3) & (x[:, 0] < 0.6),
        log_density=polynomial_density.PolynomialLogDensity(degree=8),
    )
    model.fit(samples)  # Rows in [0, 1]^d, all inside S.
    density = model.avg_  # P(p*, K), on the whole box.
    density.log_prob(points)
"""

from collections.abc import Callable
from typing import ClassVar, Optional

import torch as ch
import torch.nn

from delphi.base import papers
from delphi.configs import base
from delphi.configs.distributions.truncated import pdf
from delphi.distributions.truncated import truncated_exponential_family_distributions
from delphi.probability import log_density as log_density_models


class TruncatedPDF(
    truncated_exponential_family_distributions.TruncatedExponentialFamilyDistribution
):
    """Fits a log-density model on the unit box to samples truncated to S.

    The fitted distributions, such as ``avg_``, are the model's on the
    whole box. Fitting starts at the uniform law, theta = 0, as the paper's
    Algorithm 1 does.

    Attributes:
        log_density: The log-density model, as passed.
        log_density_: The model adapted to the sample, set by ``fit``.
    """

    references: ClassVar[tuple[papers.Paper, ...]] = (papers.DKTZ21,)
    defaults = pdf.TruncatedPDFConfig
    estimate_suffixes = ("coefficients_",)
    # The basis polynomials share coordinates, so T is correlated.
    independent_coordinates = False

    def __init__(
        self,
        phi: Optional[Callable],
        log_density: log_density_models.LogDensity,
        alpha: Optional[float] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        """Initialize TruncatedPDF.

        Args:
            phi: Truncation set oracle; None learns it from the sample.
            log_density: The model of the log-density, such as a
                ``PolynomialLogDensity``.
            alpha: Survival probability lower bound.
            hyperparameters: Config overrides, as a mapping or a config.
            generator: The source of the fit's randomness; None draws
                from torch's default generator.
        """
        super().__init__(
            phi, alpha, hyperparameters=hyperparameters, generator=generator
        )
        self.log_density = log_density
        self.log_density_: Optional[log_density_models.LogDensity] = None

    def fit(self, S: ch.Tensor):  # pylint: disable=invalid-name
        """Fit to samples S, in the config's dtype; see the base class."""
        if isinstance(S, ch.Tensor):
            S = S.to(self.dtype)  # pylint: disable=invalid-name
            self.log_density_ = self.log_density.adapt(S)
        return super().fit(S)

    def _build_distribution(self):
        """Return the adapted model's distribution and statistic."""
        model = self.log_density_ or self.log_density
        return model.distribution, model.statistic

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
        return "truncated pdf"

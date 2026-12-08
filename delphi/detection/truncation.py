# Author: pstefanou12@
"""Detecting whether a sample was truncated.

Lee, Mehrotra and Zampetakis (2026), "Smoothed Analysis of Learning from
Positive Samples", https://arxiv.org/abs/2504.10428: Corollary 5.2,
"Detecting Truncation with Exact Samples", and Corollary 5.3, "Detecting
Truncation with Approximate Samples". A sample comes either from a
distribution Q or from Q truncated to a set S* with ``Q(S*) <= 1 - beta``.
Learn the sample's support T' from it, against draws from Q (exact samples)
or from a reference R that Q is smooth with respect to (approximate
samples). Learned to accuracy ``beta / 2``, ``Q(T') > 1 - beta / 2`` holds
only when nothing was truncated, so it is the test.

The test reads ``Q(T')`` off fresh draws from the reference given, so it is
exact for Q itself; for an approximate reference, its mass of T' stands in
for Q's and must lie within about ``beta / 4`` of it.

Usage::

    detector = TruncationDetector(basis, beta=0.2)
    detector.fit(sample, reference)
    detector.truncated_
"""

import math
from typing import Optional

import torch as ch
import torch.distributions

from delphi.base import errors
from delphi.configs import base
from delphi.configs.pu_learning import (
    constrained_regression_set as constrained_regression_set_configs,
)
import delphi.oracle
from delphi.pu_learning import constrained_regression_set
import delphi.torchnomials.polynomial


class TruncationDetector:
    """Tests whether a sample from a distribution was truncated.

    Attributes:
        polynomial: The basis to learn the support over.
        beta: The least mass a truncation removes from Q, in (0, 1).
        hyperparameters: The ``ConstrainedRegressionSetConfig``.
        generator: The source of the learner's draws, or None.
        truncated_: Whether ``reference_mass_`` is at most ``1 - beta / 2``.
            A threshold on a Monte Carlo estimate, so near the threshold the
            verdict can flip with the draws; compare the gap to
            ``reference_mass_stderr_``.
        truncation_set_: The learned support of the sample, T'.
        reference_mass_: ``Q(T')``, estimated on fresh draws from the
            reference.
        evaluation_samples_: The draws ``reference_mass_`` is estimated on.
        reference_mass_stderr_: The Monte Carlo standard error of
            ``reference_mass_``. It omits the error in learning T' and, for
            an approximate reference, the reference's own error.
    """

    def __init__(
        self,
        polynomial: delphi.torchnomials.polynomial.Polynomial,
        *,
        beta: float,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize an unfit detector.

        Args:
            polynomial: The basis to learn the support over.
            beta: The least mass a truncation removes from Q, in (0, 1).
            hyperparameters: Overrides of ``ConstrainedRegressionSetConfig``,
                as a mapping or a config.
            generator: The source of the learner's draws; None draws from
                torch's default generator.

        Raises:
            errors.InvalidArgumentValueError: If beta lies outside (0, 1).
        """
        if not 0.0 < beta < 1.0:
            raise errors.InvalidArgumentValueError(
                f"beta must lie in (0, 1); got {beta}."
            )
        self.polynomial = polynomial
        self.beta = beta
        self.hyperparameters = base.resolve(
            constrained_regression_set_configs.ConstrainedRegressionSetConfig,
            hyperparameters,
        )
        self.generator = generator
        self.truncated_: Optional[bool] = None
        self.truncation_set_: Optional[delphi.oracle.Oracle] = None
        self.reference_mass_: Optional[float] = None
        self.evaluation_samples_: Optional[int] = None
        self.reference_mass_stderr_: Optional[float] = None

    def fit(
        self, sample: ch.Tensor, reference: torch.distributions.Distribution
    ) -> "TruncationDetector":
        """Test whether a sample from the reference was truncated.

        Args:
            sample: The observed samples, shaped (n, d).
            reference: Q, or a reference distribution close to it.

        Returns:
            self.
        """
        learned = constrained_regression_set.ConstrainedRegressionSet(
            self.polynomial,
            hyperparameters=self.hyperparameters,
            generator=self.generator,
        ).fit(sample, [reference])
        mass = learned.reference_mass_[0]
        draws = self.hyperparameters.evaluation_samples
        self.truncation_set_ = learned
        self.reference_mass_ = mass
        self.evaluation_samples_ = draws
        self.reference_mass_stderr_ = math.sqrt(mass * (1.0 - mass) / draws)
        self.truncated_ = mass <= 1.0 - self.beta / 2
        return self

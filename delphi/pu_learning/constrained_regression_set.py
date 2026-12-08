# Author: pstefanou12@
"""Learning a set from samples inside it and reference distributions.

Lee, Mehrotra and Zampetakis (2026), "Smoothed Analysis of Learning from
Positive Samples", https://arxiv.org/abs/2504.10428. The positives P are
drawn from ``D*`` restricted to the set; a reference D, which can only be
sampled, need only be smooth with respect to ``D*``, and its support may be
larger. Each fit solves their Constrained Regression
(``delphi.learning.constrained_regression``) over polynomials of degree at
most k, against draws U from the reference, and returns
``H = {p >= 1 - sqrt(rho)}``, which holds at least ``1 - sqrt(rho)`` of P.

Boosted-Constrained-Regression repeats a fit on fresh reference draws and
keeps the set holding the fewest. Iterative-Constrained-Regression runs
rounds, each restricting both P and the reference to the intersection of the
sets so far, and returns the intersection: a reference whose support
exceeds the truth's leaves a low degree polynomial room it cannot carve away
in one round (their Figure 2). Given several references, one of them close
to ``D*``, their algorithm for learning from positive samples and a list of
unlabeled distributions learns against each, keeps those whose set holds a
held-out share of P, and intersects them.

Usage::

    reference = torch.distributions.MultivariateNormal(mean, covariance)
    basis = hermite.Hermite(4, 2, prob=True, norm=True)
    phi = ConstrainedRegressionSet(basis).fit(positive, [reference])
    inside = phi(points)
"""

from collections.abc import Sequence
import copy
import math
from typing import Optional
import warnings

import torch as ch
import torch.distributions

from delphi.base import errors
from delphi.configs import base
from delphi.configs.pu_learning import constrained_regression_set
from delphi.learning import constrained_regression
import delphi.oracle
from delphi.sampling import rejection, rng
import delphi.torchnomials.polynomial


def _fraction(inside: ch.Tensor) -> float:
    """Return the fraction of a boolean mask that is true."""
    return int(inside.sum()) / inside.numel()


class ConstrainedRegressionSet(  # pylint: disable=too-many-instance-attributes
    delphi.oracle.Oracle
):
    """A set fit by Iterative-Constrained-Regression to positive samples.

    The sets are evaluated in the samples' dtype; each Constrained Regression
    solves in its config's, float64.

    Attributes:
        polynomial: The basis; each fitted set holds its own copy.
        hyperparameters: The ``ConstrainedRegressionSetConfig``.
        generator: The source of the split and draws, or None.
        hypotheses_: For each reference, the set of each of its rounds.
        kept_: The indices of the references whose sets are intersected.
        rounds_: The rounds run against each reference.
        reference_mass_: The learned set's mass under each reference,
            estimated on fresh draws.
        coverage_: The fraction of the positives the learned set holds. With
            one reference, these are the training positives, so it is
            in-sample and overstates coverage of new positives; with several,
            it is of the held-out positives.
    """

    def __init__(
        self,
        polynomial: delphi.torchnomials.polynomial.Polynomial,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize an unfit learner.

        Args:
            polynomial: The basis to fit over, in the samples' coordinates;
                its span must hold the constants.
            hyperparameters: Overrides of ``ConstrainedRegressionSetConfig``,
                as a mapping or a config.
            generator: The source of the holdout split and reference draws;
                None draws from torch's default generator.
        """
        self.polynomial = polynomial
        self.generator = generator
        self.hyperparameters = base.resolve(
            constrained_regression_set.ConstrainedRegressionSetConfig,
            hyperparameters,
        )
        self.hypotheses_: tuple[list[delphi.oracle.PolynomialThreshold], ...] = ()
        self.kept_: tuple[int, ...] = ()
        self.rounds_: tuple[int, ...] = ()
        self.reference_mass_: tuple[float, ...] = ()
        self.coverage_: Optional[float] = None
        self._set: Optional[delphi.oracle.Intersection] = None

    def fit(
        self,
        positive: ch.Tensor,
        references: Sequence[torch.distributions.Distribution],
    ) -> "ConstrainedRegressionSet":
        """Learn the set from positives against one or more references.

        With one reference, the set is its rounds' intersection. With
        several, at least one close to the positives' distribution, a share
        of the positives is held out, and the sets holding enough of it are
        intersected.

        Args:
            positive: Samples from inside the set, shaped (n, d).
            references: The reference distributions.

        Returns:
            self.

        Raises:
            errors.InvalidArgumentValueError: If positive is not shaped (n, d)
                with n > 0, references is empty, or several references leave no
                positives to train on after the holdout.
        """
        if positive.dim() != 2 or positive.size(0) == 0:
            raise errors.InvalidArgumentValueError(
                "positive must be shaped (n, d) with n > 0; got "
                f"{tuple(positive.shape)}."
            )
        if not references:
            raise errors.InvalidArgumentValueError("references is empty.")
        train = holdout = positive
        if len(references) > 1:
            order = ch.randperm(positive.size(0), generator=self.generator).to(
                positive.device
            )
            split = max(
                1, int(self.hyperparameters.holdout_fraction * positive.size(0))
            )
            holdout, train = positive[order[:split]], positive[order[split:]]
            if train.size(0) == 0:
                raise errors.InvalidArgumentValueError(
                    f"{positive.size(0)} positive(s) leave none to train on "
                    "after the holdout."
                )
        self.hypotheses_ = tuple(
            self._rounds(train, reference) for reference in references
        )
        sets = [delphi.oracle.Intersection(rounds) for rounds in self.hypotheses_]
        self.kept_ = (0,) if len(references) == 1 else self._keep(sets, holdout)
        self._set = delphi.oracle.Intersection([sets[i] for i in self.kept_])
        self.rounds_ = tuple(len(rounds) for rounds in self.hypotheses_)
        self.reference_mass_ = tuple(
            _fraction(self._set(self._draw(reference))) for reference in references
        )
        self.coverage_ = _fraction(self._set(holdout))
        return self

    def _rounds(
        self, positive: ch.Tensor, reference: torch.distributions.Distribution
    ) -> list[delphi.oracle.PolynomialThreshold]:
        """Run Iterative-Constrained-Regression; return each round's set."""
        hypotheses: list[delphi.oracle.PolynomialThreshold] = []
        current = delphi.oracle.Intersection(hypotheses)
        for _ in range(self.hyperparameters.rounds):
            inside = positive[current(positive)]
            if hypotheses and (
                inside.size(0) == 0
                or _fraction(current(self._draw(reference)))
                <= self.hyperparameters.gamma
            ):
                break
            hypotheses.append(self._boosted(inside, reference, current))
            current = delphi.oracle.Intersection(hypotheses)
        return hypotheses

    def _boosted(
        self,
        positive: ch.Tensor,
        reference: torch.distributions.Distribution,
        phi: delphi.oracle.Intersection,
    ) -> delphi.oracle.PolynomialThreshold:
        """Run Boosted-Constrained-Regression within phi, the sets so far."""
        fits = [
            self._fit_set(
                positive,
                rejection.rejection_sample(
                    reference,
                    phi,
                    self.hyperparameters.reference_samples or positive.size(0),
                    generator=self.generator,
                )[0],
            )
            for _ in range(self.hyperparameters.repetitions)
        ]
        # Every fit holds 1 - sqrt(rho) of the positives, so the one holding
        # the fewest fresh reference draws is the tightest.
        fresh, _ = rejection.rejection_sample(
            reference,
            phi,
            self.hyperparameters.evaluation_samples,
            generator=self.generator,
        )
        return min(fits, key=lambda fit: int(fit(fresh).sum()))

    def _draw(self, reference: torch.distributions.Distribution) -> ch.Tensor:
        """Return ``evaluation_samples`` fresh draws from reference."""
        return rng.sample(
            reference, (self.hyperparameters.evaluation_samples,), self.generator
        )

    def _fit_set(
        self, positive: ch.Tensor, reference: ch.Tensor
    ) -> delphi.oracle.PolynomialThreshold:
        """Fit Constrained Regression once; threshold at ``1 - sqrt(rho)``."""
        # Each fit reassigns only the coefficients; a deep copy would break
        # torch's weak reference from an inverse transform to its forward map.
        hypothesis = delphi.oracle.PolynomialThreshold(copy.copy(self.polynomial))
        basis = hypothesis.polynomial
        basis.coefficients = (
            constrained_regression.ConstrainedRegression(
                hyperparameters=self.hyperparameters.model_dump(
                    include=set(
                        constrained_regression.ConstrainedRegression.defaults.model_fields
                    )
                )
            )
            .fit(basis.basis(positive), basis.basis(reference))
            .coef_
        )
        hypothesis.threshold = 1.0 - math.sqrt(self.hyperparameters.rho)
        return hypothesis

    def _keep(
        self, sets: Sequence[delphi.oracle.Intersection], holdout: ch.Tensor
    ) -> tuple[int, ...]:
        """Return the references whose set holds enough of the holdout."""
        misses = [1.0 - _fraction(learned(holdout)) for learned in sets]
        kept = tuple(
            i
            for i, miss in enumerate(misses)
            if miss <= self.hyperparameters.holdout_miss
        )
        if kept:
            return kept
        warnings.warn(
            "every reference's set missed more than "
            f"{self.hyperparameters.holdout_miss} of the held-out "
            f"positives; keeping the one missing {min(misses):.3f}.",
            errors.EstimationWarning,
            stacklevel=3,
        )
        return (min(range(len(misses)), key=misses.__getitem__),)

    def __call__(self, x: ch.Tensor) -> ch.Tensor:
        """Return membership in the learned set.

        Args:
            x: Samples of shape (n, d).

        Returns:
            Boolean mask over the batch.

        Raises:
            errors.NotFittedError: If called before fit.
        """
        if self._set is None:
            raise errors.NotFittedError("the learner has not been fit.")
        return self._set(x)

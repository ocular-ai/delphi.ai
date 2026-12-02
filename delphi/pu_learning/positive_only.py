# Author: pstefanou12@
"""Learning a set from samples inside it and a reference distribution.

Lee, Mehrotra and Zampetakis (2026), "Smoothed Analysis of Learning from
Positive Samples", https://arxiv.org/abs/2504.10428. The positives P are
drawn from ``D*`` restricted to the set; the reference D, which can only be
sampled, need only be smooth with respect to ``D*``, and its support may be
larger. Each fit solves their Constrained Regression over polynomials of
degree at most k,

    min_p  mean_U |p(u)|   s.t.  mean_P min(p(x), 1) >= 1 - rho,

for draws U from the reference, and returns ``H = {p >= 1 - sqrt(rho)}``,
which holds at least ``1 - sqrt(rho)`` of P (Lemma 4.10). That threshold is
the one in ``[0, 1 - sqrt(rho)]`` holding the fewest draws of U, since the
count only falls as the threshold rises.

The program's Lagrangian at a multiplier ``lambda >= 0`` is
``mean_U |p(u)| + lambda mean_P max(1 - p(x), 0)``: weighted quantile
regression, at level 1/2 on U with target 0 and level 1 on P with target 1,
which ``L1Regression`` solves exactly. The shortfall falls as lambda rises:
lambda = 0 gives p = 0, and lambda = 1/rho already meets the constraint, as
the constant 1 does with Lagrangian value 1. The dual function is concave
and piecewise linear in lambda, and each solve gives a line touching it, so
a cutting-plane search on the bracket reaches the optimal multiplier in a
few solves. There an infeasible and a feasible fit both minimize the same
Lagrangian, on whose minimizers the objective and shortfall are affine, so
the convex combination of the two meeting the constraint is optimal. The
shortfall's convexity keeps that combination feasible regardless.

Boosted-Constrained-Regression repeats a fit on fresh reference draws and
keeps the set holding the fewest. Iterative-Constrained-Regression runs
rounds, each restricting both P and the reference to the intersection of the
sets so far, and returns the intersection: a reference whose support
exceeds the truth's leaves a low degree polynomial room it cannot carve away
in one round (their Figure 2).
Given a list of references, one of them close to ``D*``, their algorithm for
learning from positive samples and a list of unlabeled distributions learns
against each, keeps those whose set holds a held-out share of P, and
intersects them.
"""

from collections.abc import Callable, Sequence
import copy
import math
from typing import NamedTuple, Optional, Union, cast
import warnings

import torch as ch
import torch.distributions

from delphi.configs.pu_learning import positive_only as positive_only_configs
from delphi.learning import l1_regression
import delphi.oracle
from delphi.sampling import rejection
import delphi.torchnomials.polynomial


class _Fit(NamedTuple):
    """A Lagrangian minimizer, its L1 mass f on the reference, its shortfall v."""

    coefficients: ch.Tensor
    mass: float
    shortfall: float


def _constrained_regression(
    positive: ch.Tensor,
    reference: ch.Tensor,
    config: positive_only_configs.PositiveOnlyLearnerConfig,
) -> ch.Tensor:
    """Run Constrained Regression over the span of the basis.

    Args:
        positive: The basis evaluated at the positives, shaped (n, k).
        reference: The basis evaluated at the reference draws, shaped
            (m, k). Its span must hold the constant 1.
        config: The learner's config; ``rho`` is the tolerance.

    Returns:
        The coefficients c, shaped (k,), of p in the basis.
    """
    positive, reference = positive.to(ch.float64), reference.to(ch.float64)
    n, m = positive.size(0), reference.size(0)
    # The optimum does not depend on the basis, and one orthonormal
    # under the sample keeps the Newton systems well conditioned. On a small
    # discrete support the columns can be dependent there, so the null
    # directions, which change nothing on the sample, are dropped.
    _, scales, directions = ch.linalg.svd(  # pylint: disable=not-callable
        ch.cat([reference / math.sqrt(m), positive / math.sqrt(n)]),
        full_matrices=False,
    )
    kept = scales > config.rank_tolerance * scales[0]
    to_orthonormal = directions[kept].T / scales[kept]
    features = ch.cat([reference, positive]) @ to_orthonormal
    targets = ch.cat([features.new_zeros(m), features.new_ones(n)])
    quantiles = ch.cat([features.new_full((m,), 0.5), features.new_ones(n)])

    def solve(multiplier: float) -> _Fit:
        # The solver's objective is 2 w rho_tau(r): |p| / m on the reference
        # rows, and multiplier max(1 - p, 0) / n on the positives.
        weights = ch.cat(
            [
                features.new_full((m,), 1.0 / m),
                features.new_full((n,), multiplier / (2 * n)),
            ]
        )
        regression = l1_regression.L1Regression()
        coefficients = cast(
            ch.Tensor, regression.fit(features, targets, weights, quantiles).coef_
        )
        values = features @ coefficients
        return _Fit(
            coefficients, float(values[:m].abs().mean()), _shortfall(values[m:])
        )

    low = _Fit(features.new_zeros(features.size(1)), 0.0, 1.0)
    low, high = _bracket_multiplier(solve, low, solve(1.0 / config.rho), config)
    weight = 0.0
    if low.shortfall > high.shortfall:
        weight = min(
            max((config.rho - high.shortfall) / (low.shortfall - high.shortfall), 0.0),
            1.0,
        )
    combined = weight * low.coefficients + (1.0 - weight) * high.coefficients
    return to_orthonormal @ combined


def _bracket_multiplier(
    solve: Callable[[float], _Fit],
    low: _Fit,
    high: _Fit,
    config: positive_only_configs.PositiveOnlyLearnerConfig,
) -> tuple[_Fit, _Fit]:
    """Return minimizers on either side of the optimal multiplier.

    The dual ``g(lambda) = min_p f + lambda v`` is concave and piecewise
    linear, and each fit's ``f + lambda v`` is a line touching it. The next
    multiplier is where the bracket's two lines meet; once a solve there
    touches that point, both fits minimize the Lagrangian at the optimal
    multiplier. Short of it, the meeting value less the solve's bounds the
    combined fit's excess objective.

    Args:
        solve: Returns the Lagrangian's minimizer at a multiplier.
        low: A fit with shortfall above rho.
        high: A fit with shortfall at most rho.
        config: The learner's config; ``rho`` is the tolerance.
    """
    for _ in range(config.max_multiplier_steps):
        if high.shortfall >= low.shortfall:
            break
        multiplier = (high.mass - low.mass) / (low.shortfall - high.shortfall)
        meeting = low.mass + multiplier * low.shortfall
        fit = solve(multiplier)
        value = fit.mass + multiplier * fit.shortfall
        slack = config.multiplier_tolerance * (1.0 + abs(meeting))
        if value >= meeting - slack:
            break
        if fit.shortfall > config.rho:
            low = fit
        else:
            high = fit
    return low, high


def _shortfall(values: ch.Tensor) -> float:
    """Return ``mean max(1 - p, 0)``, the constraint's shortfall."""
    return float((1.0 - values).clamp_min(0.0).mean())


class _Intersection(delphi.oracle.Oracle):  # pylint: disable=too-few-public-methods
    """The intersection of the learner's sets; of none, all of space."""

    def __init__(self, oracles: Sequence[Callable[[ch.Tensor], ch.Tensor]]):
        """Initialize with membership predicates, each returning a mask (n,)."""
        self.oracles = list(oracles)

    def __call__(self, x: ch.Tensor) -> ch.Tensor:
        """Return membership in every set, a mask over the batch of x."""
        inside = ch.ones(x.size(0), dtype=ch.bool, device=x.device)
        for oracle in self.oracles:
            inside &= oracle(x).reshape(-1)
        return inside


def _sample(
    reference: torch.distributions.Distribution,
    num_samples: int,
    phi: Optional[delphi.oracle.Oracle] = None,
) -> ch.Tensor:
    """Draw from the reference, inside the set phi when one is given."""
    if phi is None:
        return reference.sample((num_samples,))
    samples, _ = rejection.rejection_sample(reference, phi, num_samples)
    return samples[:num_samples]


class PositiveOnlyLearner(delphi.oracle.Oracle):  # pylint: disable=too-many-instance-attributes
    """A set learned from positive samples against reference distributions.

    Usage::

        reference = torch.distributions.MultivariateNormal(mean, covariance)
        learner = PositiveOnlyLearner(hermite.Hermite(4, 2, prob=True, norm=True))
        learner.fit(positive, reference)
        inside = learner(points)

    Attributes:
        polynomial: The basis; each fitted set holds its own copy.
        hyperparameters: The ``PositiveOnlyLearnerConfig``.
        hypotheses_: With one reference, the set of each round; with a list,
            the learner of each reference kept.
        learners_: With a list of references, each one's fitted learner.
        kept_: With a list of references, the indices of those kept.
        rounds_: The rounds run; with a list, one count per reference.
        reference_mass_: The learned set's mass under the reference,
            estimated on fresh draws; with a list, one per reference.
        coverage_: The fraction of the positives the learned set holds; with
            a list, of the held-out positives.
    """

    def __init__(
        self,
        polynomial: delphi.torchnomials.polynomial.Polynomial,
        *,
        hyperparameters: Optional[dict] = None,
    ):
        """Initialize an unfit learner.

        Args:
            polynomial: The basis to fit over, in the samples' coordinates;
                its span must hold the constants.
            hyperparameters: Overrides of ``PositiveOnlyLearnerConfig``.
        """
        self.polynomial = polynomial
        self.hyperparameters = positive_only_configs.PositiveOnlyLearnerConfig(
            **(hyperparameters or {})
        )
        self.hypotheses_: list[delphi.oracle.Oracle] = []
        self.learners_: list[PositiveOnlyLearner] = []
        self.kept_: tuple[int, ...] = ()
        self.rounds_: Union[int, tuple[int, ...]] = 0
        self.reference_mass_: Union[float, tuple[float, ...], None] = None
        self.coverage_: Optional[float] = None
        self._set: Optional[_Intersection] = None

    def fit(
        self,
        positive: ch.Tensor,
        reference: Union[
            torch.distributions.Distribution,
            Sequence[torch.distributions.Distribution],
        ],
    ) -> "PositiveOnlyLearner":
        """Learn the set from positives and one reference or a list of them.

        Args:
            positive: Samples from inside the set, shaped (n, d).
            reference: The reference distribution; or a sequence of them,
                at least one close to the positives' distribution.

        Returns:
            self.

        Raises:
            ValueError: If positive is not shaped (n, d) with n > 0, or the
                sequence of references is empty.
        """
        if positive.dim() != 2 or positive.size(0) == 0:
            raise ValueError(
                f"positive must be shaped (n, d) with n > 0; got {tuple(positive.shape)}."
            )
        positive = positive.to(ch.float64)
        if isinstance(reference, torch.distributions.Distribution):
            self._fit_one(positive, reference)
        else:
            references = list(reference)
            if not references:
                raise ValueError("the sequence of references is empty.")
            self._fit_list(positive, references)
        return self

    def _fit_one(
        self, positive: ch.Tensor, reference: torch.distributions.Distribution
    ) -> None:
        """Run Iterative-Constrained-Regression against one reference."""
        hypotheses: list[delphi.oracle.Oracle] = []
        current = _Intersection(hypotheses)
        for _ in range(self.hyperparameters.rounds):
            mass = float(current(self._draw(reference)).double().mean())
            inside = positive[current(positive)]
            if hypotheses and (
                mass <= self.hyperparameters.gamma or inside.size(0) == 0
            ):
                break
            hypotheses.append(
                self._boosted(inside, reference, current if hypotheses else None)
            )
            current = _Intersection(hypotheses)
        self.hypotheses_ = hypotheses
        self._set = current
        self.rounds_ = len(hypotheses)
        self.reference_mass_ = float(
            current(self._draw(reference)).double().mean(),
        )
        self.coverage_ = float(current(positive).double().mean())

    def _boosted(
        self,
        positive: ch.Tensor,
        reference: torch.distributions.Distribution,
        phi: Optional[delphi.oracle.Oracle],
    ) -> delphi.oracle.PolynomialThreshold:
        """Run Boosted-Constrained-Regression, keeping the sparsest fit.

        Returns the fit holding the fewest fresh reference draws. The draws
        are restricted to phi, the intersection so far, when one is given.
        """
        draws = self.hyperparameters.reference_samples or positive.size(0)
        fits = [
            self._fit_set(positive, _sample(reference, draws, phi))
            for _ in range(self.hyperparameters.repetitions)
        ]
        if len(fits) == 1:
            return fits[0]
        fresh = self._draw(reference, phi)
        return min(fits, key=lambda fit: int(fit(fresh).sum()))

    def _fit_set(
        self, positive: ch.Tensor, reference: ch.Tensor
    ) -> delphi.oracle.PolynomialThreshold:
        """Fit Constrained Regression once; threshold at ``1 - sqrt(rho)``."""
        # Each fit reassigns only the coefficients; a deep copy would break
        # torch's weak reference from an inverse transform to its forward map.
        hypothesis = delphi.oracle.PolynomialThreshold(copy.copy(self.polynomial))
        basis = hypothesis.polynomial
        basis.coefficients = _constrained_regression(
            basis.basis(positive),
            basis.basis(reference.to(positive)),
            self.hyperparameters,
        )
        hypothesis.threshold = 1.0 - math.sqrt(self.hyperparameters.rho)
        return hypothesis

    def _fit_list(
        self,
        positive: ch.Tensor,
        references: list[torch.distributions.Distribution],
    ) -> None:
        """Learn from a list of references, intersecting the good ones."""
        order = ch.randperm(positive.size(0), device=positive.device)
        holdout_size = max(
            1, int(self.hyperparameters.holdout_fraction * positive.size(0))
        )
        holdout, train = positive[order[:holdout_size]], positive[order[holdout_size:]]
        learners = [
            PositiveOnlyLearner(
                self.polynomial,
                hyperparameters=self.hyperparameters.model_dump(),
            ).fit(train, reference)
            for reference in references
        ]
        misses = [1.0 - float(learner(holdout).double().mean()) for learner in learners]
        kept = [
            i
            for i, miss in enumerate(misses)
            if miss <= self.hyperparameters.holdout_miss
        ]
        if not kept:
            kept = [min(range(len(misses)), key=misses.__getitem__)]
            warnings.warn(
                "every reference's set missed more than "
                f"{self.hyperparameters.holdout_miss} of the held-out "
                f"positives; keeping the one missing {min(misses):.3f}.",
                stacklevel=3,
            )
        self.learners_ = learners
        self.kept_ = tuple(kept)
        self.hypotheses_ = [learners[i] for i in kept]
        self._set = _Intersection(self.hypotheses_)
        self.rounds_ = tuple(cast(int, learner.rounds_) for learner in learners)
        self.reference_mass_ = tuple(
            float(self._set(self._draw(reference)).double().mean())
            for reference in references
        )
        self.coverage_ = float(self._set(holdout).double().mean())

    def _draw(
        self,
        reference: torch.distributions.Distribution,
        phi: Optional[delphi.oracle.Oracle] = None,
    ) -> ch.Tensor:
        """Return fresh reference draws for evaluation, in float64."""
        return _sample(reference, self.hyperparameters.evaluation_samples, phi).to(
            ch.float64
        )

    def __call__(self, x: ch.Tensor) -> ch.Tensor:
        """Return membership in the learned set.

        Args:
            x: Samples of shape (n, d).

        Returns:
            Boolean mask over the batch.

        Raises:
            RuntimeError: If called before fit.
        """
        if self._set is None:
            raise RuntimeError("the learner has not been fit.")
        return self._set(x.to(ch.float64))

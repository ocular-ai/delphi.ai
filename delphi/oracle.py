# Author: pstefanou12@
"""Truncation sets.

A known truncation set is a predicate the caller supplies, as a plain
callable or as one of the sets here. ``Intervals``, ``HalfSpace`` and
``Box`` describe their shape as well as membership, and ``Intervals``
gives a Gaussian's moments on it in closed form, which the estimators use
in place of sampling. ``Identity`` admits everything, ``Intersection``
combines sets, ``Scaled`` rescales one, ``RecoveredSet`` is estimated from
samples drawn inside it, and ``PolynomialThreshold`` is learned from
labeled samples.

Usage::

    phi = Intervals((-math.inf, -1.0), (2.0, math.inf))
    inside = phi(z)
    moments = phi.gaussian_moments(loc, variance, 4)
    moments.mean, moments.central[0]  # E[z | S] and Var[z | S].
"""

import abc
from collections.abc import Callable, Sequence
import copy
import dataclasses
import math
from typing import Optional, Union, cast
import warnings

import numpy.polynomial.legendre
import torch as ch
import torch.distributions

from delphi.configs import base
from delphi.learning import l1_regression
from delphi.torchnomials import hermite
import delphi.torchnomials.polynomial
import delphi.transformations.transformation

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
# The by-parts recursion cancels terms of order the edge's square, so an
# interval farther than this many sds from the mean, or narrow, takes
# quadrature: narrow when its width times its distance from the mean, at
# least one, is at most _NARROW_WIDTH, so its tiny variance is not a
# difference of order-one terms.
_BODY = 2.0
_NARROW_WIDTH = 2.0
# Where the standardized log density falls this far below an interval's
# edge, the mass beyond is below a double's resolution of the mass before.
_TAIL_LOG_DENSITY = 40.0
# Gauss-Legendre nodes and weights on (-1, 1), 32 of them, within 1e-12
# of mpmath on the moments of every interval tested.
_LEGENDRE_RULE = tuple(
    ch.from_numpy(part) for part in numpy.polynomial.legendre.leggauss(32)
)


@dataclasses.dataclass(frozen=True)
class GaussianMoments:
    """Moments of ``z ~ N(loc, variance)`` conditioned on ``z in S``.

    Attributes:
        log_mass: ``log P(z in S)``, shaped as loc.
        mean: ``E[z | S]``, shaped as loc.
        central: ``E[(z - E[z | S])^j | S]`` for j from 2 up, stacked first.
    """

    log_mass: ch.Tensor
    mean: ch.Tensor
    central: ch.Tensor


class Oracle(abc.ABC):
    """Base class for truncation sets.

    A set on a scalar whose Gaussian moments have a closed form sets
    ``has_gaussian_moments`` and overrides ``gaussian_moments``.
    """

    has_gaussian_moments: bool = False

    @abc.abstractmethod
    def __call__(self, x):
        """Return membership of each sample.

        Args:
            x: Samples to check membership of.
        """

    def gaussian_moments(
        self, loc: ch.Tensor, variance: ch.Tensor, order: int
    ) -> GaussianMoments:
        """Return the mass and moments on S of ``z ~ N(loc, variance)``.

        Args:
            loc: Means, of any shape.
            variance: Variances, broadcastable to loc.
            order: The highest moment, at least 1.

        Returns:
            The moments up to order, in float64.

        Raises:
            NotImplementedError: Unless ``has_gaussian_moments`` is set.
        """
        raise NotImplementedError(f"{type(self).__name__} has no closed form.")


class Identity(Oracle):  # pylint: disable=too-few-public-methods
    """Oracle admitting every sample: nothing is truncated.

    Survival mass is 1, so a procedure given this set has nothing to correct
    for and reduces to the untruncated MLE.
    """

    def __call__(self, x: ch.Tensor) -> ch.Tensor:
        """Return membership for every sample.

        Args:
            x: Samples of shape (..., dims).

        Returns:
            Mask over the batch dims, all true.
        """
        return ch.ones(x.shape[:-1], dtype=ch.bool)


class Intersection(Oracle):  # pylint: disable=too-few-public-methods
    """The intersection of sets; of none, all of space.

    Attributes:
        oracles: The sets intersected.
    """

    def __init__(self, oracles: Sequence[Callable[[ch.Tensor], ch.Tensor]]):
        """Initialize the intersection.

        Args:
            oracles: Membership predicates, each returning a mask shaped (n,).
        """
        self.oracles = list(oracles)

    def __call__(self, x: ch.Tensor) -> ch.Tensor:
        """Return membership in every set.

        Args:
            x: Samples of shape (n, dims).

        Returns:
            Boolean mask over the batch.
        """
        inside = ch.ones(x.size(0), dtype=ch.bool, device=x.device)
        for oracle in self.oracles:
            inside &= oracle(x).reshape(-1)
        return inside


class Intervals(Oracle):
    """A union of disjoint open intervals ``(low, high)`` on a scalar.

    Ends may be infinite. A Gaussian's moments on the set have a closed
    form, so the estimators need not sample them.

    Attributes:
        bounds: The (low, high) intervals, sorted.
    """

    has_gaussian_moments = True

    def __init__(self, *bounds: tuple[float, float]):
        """Initialize the union.

        Args:
            *bounds: The (low, high) intervals; ends may be infinite.

        Raises:
            ValueError: If none is given, one is empty, or two overlap.
        """
        ordered = sorted((float(low), float(high)) for low, high in bounds)
        if not ordered:
            raise ValueError("Intervals needs at least one interval.")
        for low, high in ordered:
            if not low < high:
                raise ValueError(f"interval ({low}, {high}) is empty.")
        for (_, high), (low, _) in zip(ordered, ordered[1:], strict=False):
            if low < high:
                raise ValueError(f"intervals overlap: {bounds}.")
        self.bounds = tuple(ordered)

    def __call__(self, z: ch.Tensor) -> ch.Tensor:
        """Return elementwise membership, a mask shaped as z."""
        kept = ch.zeros_like(z, dtype=ch.bool)
        for low, high in self.bounds:
            kept |= (z > low) & (z < high)
        return kept

    def __repr__(self) -> str:
        """Return the constructor call that rebuilds the set."""
        return f"Intervals{self.bounds}"

    def gaussian_moments(
        self, loc: ch.Tensor, variance: ch.Tensor, order: int
    ) -> GaussianMoments:
        """Return the mass and moments, interval by interval, then mixed.

        In standardized units ``u = (z - loc) / sd``, an interval ``(a, b)``
        of mass Z has ``E[u] = [phi(a) - phi(b)] / Z`` and, about it, ``v =
        u - E[u]`` has ``E[v^k] = (k - 1) E[v^(k-2)] - E[u] E[v^(k-1)] +
        [(a - E[u])^(k-1) phi(a) - (b - E[u])^(k-1) phi(b)] / Z``, by parts;
        its mass comes from ``log_ndtr`` on its side of the mean, so far tails
        keep their precision. That recursion cancels terms of order one, so
        an interval narrow against the density's local scale, whose
        variance is tiny, takes Gauss-Legendre quadrature in its own
        coordinates instead. No central moment is ever the difference of
        two raw ones.
        """
        loc = loc.double()
        sd = ch.as_tensor(variance, dtype=ch.float64).sqrt()
        low, high = ch.tensor(self.bounds, dtype=ch.float64).T
        lower = (low - loc[..., None]) / sd[..., None]
        upper = (high - loc[..., None]) / sd[..., None]
        # Past _TAIL_LOG_DENSITY below its edge nearest the mean, an
        # interval off the mean keeps no mass a double resolves.
        near = ch.where(lower > 0.0, lower, ch.where(upper < 0.0, -upper, 0.0))
        reach = (near.pow(2) + 2.0 * _TAIL_LOG_DENSITY).sqrt()
        clipped_lower = ch.where(upper < 0.0, lower.clamp_min(-reach), lower)
        clipped_upper = ch.where(lower > 0.0, upper.clamp_max(reach), upper)
        middle = _finite((clipped_lower + clipped_upper) / 2.0)
        width = _finite(clipped_upper - clipped_lower)
        quadrature = (width > 0.0) & (
            (near > _BODY) | (width * middle.abs().clamp_min(1.0) <= _NARROW_WIDTH)
        )
        log_mass, mean, *central = _recursion_moments(lower, upper, order)
        if bool(quadrature.any()):
            by_quadrature = _quadrature_moments(
                middle[quadrature], width[quadrature], order
            )
            for moment, by_rule in zip(
                [log_mass, mean, *central], by_quadrature, strict=True
            ):
                moment[quadrature] = by_rule
        # The union's moments, from its intervals' by the law of total
        # cumulants about each interval's offset from the union's mean.
        total = ch.logsumexp(log_mass, -1)
        share = (log_mass - total[..., None]).exp()
        union_mean = (share * mean).sum(-1)
        offset = mean - union_mean[..., None]
        about = [ch.ones_like(mean), ch.zeros_like(mean), *central]
        mixed = [
            (
                share
                * sum(
                    math.comb(k, i) * about[i] * offset ** (k - i) for i in range(k + 1)
                )
            ).sum(-1)
            * sd**k
            for k in range(2, order + 1)
        ]
        return GaussianMoments(
            log_mass=total,
            mean=loc + sd * union_mean,
            central=ch.stack(mixed) if mixed else loc.new_zeros(0, *loc.shape),
        )


def _recursion_moments(
    lower: ch.Tensor, upper: ch.Tensor, order: int
) -> list[ch.Tensor]:
    """Return each standardized interval's log mass, mean and central moments."""
    log_mass = _log_normal_mass(lower, upper)
    edge_lower = _density_over(lower, log_mass)
    edge_upper = _density_over(upper, log_mass)
    mean = edge_lower - edge_upper
    lower, upper = _finite(lower - mean), _finite(upper - mean)
    # E[v^k] for k = 0, 1, ...; E[v] is zero up to rounding.
    centered = [ch.ones_like(mean), ch.zeros_like(mean)]
    for k in range(2, order + 1):
        edge_lower, edge_upper = edge_lower * lower, edge_upper * upper
        centered.append(
            (k - 1) * centered[k - 2] - mean * centered[k - 1] + edge_lower - edge_upper
        )
    return [log_mass, mean, *centered[2:]]


def _quadrature_moments(
    middle: ch.Tensor, width: ch.Tensor, order: int
) -> list[ch.Tensor]:
    """Return what ``_recursion_moments`` does, by Gauss-Legendre quadrature.

    Exact to double precision on an interval whose width times its distance
    from the mean, at least one, is at most ``_NARROW_WIDTH``.
    """
    nodes, weights = _LEGENDRE_RULE
    half = width[..., None] / 2.0
    offsets = half * nodes
    # The density over its value at the middle, which the clipping bounds
    # within exp(_TAIL_LOG_DENSITY) of one.
    density = weights * (-middle[..., None] * offsets - 0.5 * offsets.pow(2)).exp()
    total = density.sum(-1)
    log_mass = total.log() + half[..., 0].log() - 0.5 * middle.pow(2) - _LOG_SQRT_2PI
    share = density / total[..., None]
    shift = (share * offsets).sum(-1)
    centered = offsets - shift[..., None]
    central = []
    power = centered
    for _ in range(2, order + 1):
        power = power * centered
        central.append((share * power).sum(-1))
    return [log_mass, middle + shift, *central]


def _log_normal_mass(lower: ch.Tensor, upper: ch.Tensor) -> ch.Tensor:
    """Return ``log(Phi(upper) - Phi(lower))``, from the tail nearer each."""
    above = lower > 0.0
    left = ch.where(above, -upper, lower)
    right = ch.where(above, -lower, upper)
    log_right = ch.special.log_ndtr(right)  # pylint: disable=not-callable
    ratio = ch.exp(ch.special.log_ndtr(left) - log_right)  # pylint: disable=not-callable
    return log_right + ch.log1p(-ratio)


def _density_over(x: ch.Tensor, log_mass: ch.Tensor) -> ch.Tensor:
    """Return the standard normal density at x over the mass; 0 at infinite x."""
    log_density = -0.5 * _finite(x).pow(2) - _LOG_SQRT_2PI - log_mass
    return ch.where(x.isinf(), 0.0, log_density.exp())


def _finite(x: ch.Tensor) -> ch.Tensor:
    """Return x with its infinite entries zeroed."""
    return ch.where(x.isinf(), 0.0, x)


class Scaled(Oracle):
    """The set ``{z : scale z in S}`` of another set S.

    Keeps S's closed form, if it has one.

    Attributes:
        oracle: The set S, an ``Oracle`` or a plain callable.
        scale: The factor z is multiplied by before S tests it.
    """

    def __init__(self, oracle: Callable, scale: Union[float, ch.Tensor]):
        """Initialize the rescaled set.

        Args:
            oracle: The set S.
            scale: The factor, positive.
        """
        self.oracle = oracle
        self.scale = scale

    @property
    def has_gaussian_moments(self) -> bool:  # type: ignore[override]
        """Whether S has a closed form."""
        return isinstance(self.oracle, Oracle) and self.oracle.has_gaussian_moments

    def __call__(self, z: ch.Tensor) -> ch.Tensor:
        """Return S's membership at ``scale z``."""
        return self.oracle(z * self.scale)

    def gaussian_moments(
        self, loc: ch.Tensor, variance: ch.Tensor, order: int
    ) -> GaussianMoments:
        """Return S's moments of ``scale z``, divided by ``scale^j``."""
        oracle = cast(Oracle, self.oracle)
        scale = ch.as_tensor(self.scale, dtype=ch.float64)
        moments = oracle.gaussian_moments(
            loc.double() * scale, ch.as_tensor(variance).double() * scale**2, order
        )
        powers = scale ** ch.arange(2, order + 1, dtype=ch.float64)
        central = moments.central
        return GaussianMoments(
            log_mass=moments.log_mass,
            mean=moments.mean / scale,
            central=central / powers.reshape(-1, *[1] * (central.dim() - 1)),
        )


class HalfSpace(Oracle):  # pylint: disable=too-few-public-methods
    """The half-space ``{x : normal^T x >= offset}``.

    Attributes:
        normal: The normal vector, shaped (d,).
        offset: The threshold on ``normal^T x``.
    """

    def __init__(self, normal: ch.Tensor, offset: float):
        """Initialize the half-space.

        Args:
            normal: The normal vector, shaped (d,).
            offset: The threshold on ``normal^T x``.
        """
        self.normal = normal
        self.offset = offset

    def __call__(self, x: ch.Tensor) -> ch.Tensor:
        """Return membership of samples shaped (..., d), a mask over the batch."""
        return x @ self.normal.to(x.dtype) >= self.offset


class Box(Oracle):  # pylint: disable=too-few-public-methods
    """The box ``{x : low <= x <= high}``, coordinatewise; ends may be infinite.

    Attributes:
        low: Lower ends, shaped (d,).
        high: Upper ends, shaped (d,).
    """

    def __init__(self, low: ch.Tensor, high: ch.Tensor):
        """Initialize the box.

        Args:
            low: Lower ends, shaped (d,).
            high: Upper ends, shaped (d,).

        Raises:
            ValueError: If the ends' shapes differ or a side is empty.
        """
        if low.shape != high.shape or not bool((low < high).all()):
            raise ValueError(f"expected low < high of one shape; got {low}, {high}.")
        self.low = low
        self.high = high

    def __call__(self, x: ch.Tensor) -> ch.Tensor:
        """Return membership of samples shaped (..., d), a mask over the batch."""
        low, high = self.low.to(x.dtype), self.high.to(x.dtype)
        return ((x >= low) & (x <= high)).all(-1)


class RecoveredSet(Oracle):  # pylint: disable=too-few-public-methods
    """A truncation set recovered from samples drawn inside it.

    Kontonis et al. (2019), Theorem 6. Fit to samples from a law ``D``
    supported on the set S, the probabilist Hermite expansion ``psi_k``
    estimates ``dD / dN(0, I)``, which is ``1_S p / (alpha N(0, I))`` for the
    untruncated density p. Given a fitted ``p``, the ratio
    ``psi_k N(0, I) / p`` approximates ``1_S / alpha``: ``1 / alpha`` on the
    set and zero off it. Any fitted distribution with a ``log_prob`` serves.

    The paper thresholds the ratio at one half. When alpha is small, that
    sits next to the outside level, where the expansion's ringing crosses
    it: a Sierpinski set at 2% mass came back wrong on 24% of the
    population. Here the threshold is half the ratio's median over the
    fitting samples, all inside S, which estimates the midpoint between the
    two levels without knowing alpha; the same set came back wrong on 6%.

    Usage::

        recovered = RecoveredSet(degree, standardization).fit(samples)
        inside = recovered.given(fitted_distribution)(points)

    Attributes:
        degree: Degree of the Hermite expansion.
        transformation: Coordinates the expansion is fit in; the identity
            when None.
        polynomial: The fitted expansion, set by fit.
        distribution: The fitted distribution in those coordinates, set by
            ``given``.
        threshold: The membership threshold on the ratio, set by ``given``.
    """

    def __init__(
        self,
        degree: int,
        transformation: Optional[
            delphi.transformations.transformation.Transformation
        ] = None,
    ):
        """Initialize an unfit set estimate.

        Args:
            degree: Degree of the Hermite expansion.
            transformation: Fitted change of coordinates to expand in.
        """
        self.degree = degree
        self.transformation = transformation
        self.polynomial: Optional[hermite.Hermite] = None
        self.distribution: Optional[torch.distributions.Distribution] = None
        self.threshold: Optional[float] = None
        # The fitting samples, in the expansion's coordinates, which set the
        # threshold once a distribution is given.
        self._samples: Optional[ch.Tensor] = None

    def fit(self, samples: ch.Tensor) -> "RecoveredSet":
        """Fit the expansion to samples from inside the set.

        Args:
            samples: Samples of shape (n, dims), in original coordinates.

        Returns:
            self.
        """
        z = self.transform(samples)
        self.polynomial = hermite.Hermite(
            self.degree, z.size(1), prob=True, norm=True
        ).fit(z)
        self._samples = z
        return self

    def given(self, distribution: torch.distributions.Distribution) -> "RecoveredSet":
        """Return a copy that decides membership against a fitted distribution.

        Args:
            distribution: The fitted untruncated distribution, in the
                transformation's coordinates.

        Returns:
            The bound copy.

        Raises:
            RuntimeError: If called before fit.
        """
        if self._samples is None:
            raise RuntimeError("the recovered set has not been fit.")
        bound = copy.copy(self)
        bound.distribution = distribution
        bound.threshold = 0.5 * float(bound.ratio(self._samples).median())
        return bound

    def transform(self, x: ch.Tensor) -> ch.Tensor:
        """Return x in the expansion's coordinates, in float64."""
        if self.transformation is None:
            return x.to(ch.float64)
        return self.transformation.transform(x)

    def weighted_indicator(self, z: ch.Tensor) -> ch.Tensor:
        """Return ``psi_k``, clipped at zero as Theorem 4 defines it.

        Args:
            z: Points of shape (n, dims), in the expansion's coordinates.

        Returns:
            Shaped (n,).

        Raises:
            RuntimeError: If called before fit.
        """
        if self.polynomial is None:
            raise RuntimeError("the recovered set has not been fit.")
        return self.polynomial(z).clamp(min=0.0)

    def ratio(self, z: ch.Tensor) -> ch.Tensor:
        """Return ``psi_k N(0, I) / p``, which approximates ``1_S / alpha``.

        Args:
            z: Points of shape (n, dims), in the expansion's coordinates.

        Returns:
            Shaped (n,).

        Raises:
            RuntimeError: If no fitted distribution has been given.
        """
        if self.distribution is None:
            raise RuntimeError("membership needs a fitted distribution; call given.")
        reference = torch.distributions.MultivariateNormal(
            ch.zeros(z.size(1), dtype=z.dtype), ch.eye(z.size(1), dtype=z.dtype)
        )
        log_ratio = reference.log_prob(z) - self.distribution.log_prob(z)
        return self.weighted_indicator(z) * log_ratio.exp()

    def __call__(self, x: ch.Tensor) -> ch.Tensor:
        """Return membership in the recovered set.

        Args:
            x: Samples of shape (n, dims), in original coordinates.

        Returns:
            Boolean mask over the batch.

        Raises:
            RuntimeError: If no fitted distribution has been given.
        """
        if self.threshold is None:
            raise RuntimeError("membership needs a fitted distribution; call given.")
        return self.ratio(self.transform(x)) > self.threshold


class PolynomialThreshold(Oracle):  # pylint: disable=too-few-public-methods
    """The set ``{x : p(x) >= tau}`` of a polynomial fit to 0/1 labels.

    Kalai, Klivans, Mansour and Servedio (2008): fit p over a polynomial
    basis by L1 regression on the labels, then take the threshold tau with
    the least weighted error on the same sample. The basis decides the
    hypothesis class and how well conditioned the regression is.

    Learning a truncation set, the labels come from the positive-unlabeled
    reduction (Lee et al., 2024, Definition 4): 1 for the observed samples,
    all inside the set, and 0 for draws from a reference distribution,
    inside or outside it.

    Usage::

        learned = PolynomialThreshold(hermite.Hermite(4, 2, prob=True, norm=True))
        learned.fit(X, y)
        inside = learned(X_new)

    Attributes:
        polynomial: The basis, whose coefficients fit sets.
        hyperparameters: The L1 regression's config.
        threshold: tau, set by fit.
        regression: The fitted L1 regression, set by fit.
    """

    def __init__(
        self,
        polynomial: delphi.torchnomials.polynomial.Polynomial,
        *,
        hyperparameters: base.Hyperparameters = None,
    ):
        """Initialize an unfit threshold over a polynomial basis.

        Args:
            polynomial: The basis to regress over; fit overwrites its
                coefficients.
            hyperparameters: Overrides of the L1 regression's config, as a
                mapping or a config.
        """
        self.polynomial = polynomial
        self.hyperparameters = base.resolve(
            l1_regression.L1Regression.defaults, hyperparameters
        )
        self.threshold: Optional[float] = None
        self.regression: Optional[l1_regression.L1Regression] = None

    def fit(
        self,
        X: ch.Tensor,  # pylint: disable=invalid-name
        y: ch.Tensor,
        weights: Optional[ch.Tensor] = None,
    ) -> "PolynomialThreshold":
        """Fit p by L1 regression on the labels, then choose tau.

        Args:
            X: Samples of shape (n, dims).
            y: 0/1 labels, shaped (n,).
            weights: Nonnegative sample weights, shaped (n,); ones if None.

        Returns:
            self.
        """
        design = self.polynomial.basis(X).to(ch.float64)
        target = y.to(design)
        weights = ch.ones_like(target) if weights is None else weights.to(design)
        # The basis is orthonormal under its own weight, not under this
        # sample: at degree 24 its columns reached condition number 5e9 and
        # the solver stalled. L1 regression's optimum does not depend on the
        # basis, so solve in one orthonormal under the weighted sample.
        _, factor = ch.linalg.qr(design * weights.sqrt()[:, None])  # pylint: disable=not-callable
        orthonormal = ch.linalg.solve_triangular(factor, design, upper=True, left=False)  # pylint: disable=not-callable
        self.regression = l1_regression.L1Regression(
            hyperparameters=self.hyperparameters
        ).fit(orthonormal, target, weights)
        if not self.regression.converged_:
            warnings.warn(
                "the L1 regression stopped without converging (duality gap "
                f"{self.regression.gap_:.2e}); the threshold may be poor.",
                stacklevel=2,
            )
        solution = cast(ch.Tensor, self.regression.coef_)[:, None]
        coefficients = ch.linalg.solve_triangular(factor, solution, upper=True)[:, 0]  # pylint: disable=not-callable
        self.polynomial.coefficients = coefficients
        self.threshold = _least_error_threshold(design @ coefficients, target, weights)
        return self

    def __call__(self, X: ch.Tensor) -> ch.Tensor:  # pylint: disable=invalid-name
        """Return membership, ``p(x) >= tau``.

        Args:
            X: Samples of shape (n, dims).

        Returns:
            Boolean mask over the batch.

        Raises:
            RuntimeError: If called before fit.
        """
        if self.threshold is None:
            raise RuntimeError("the threshold has not been fit.")
        return self.polynomial(X) >= self.threshold


def _least_error_threshold(
    scores: ch.Tensor, labels: ch.Tensor, weights: ch.Tensor
) -> float:
    """Return the tau minimizing the weighted error of ``scores >= tau``.

    Candidates are the midpoints between consecutive distinct scores, plus
    one below and one above them all; sorting makes every candidate's error
    a cumulative sum.
    """
    order = scores.argsort()
    sorted_scores = scores[order]
    positive = weights[order] * labels[order]
    negative = weights[order] * (1.0 - labels[order])
    # Cutting after k predicts the first k + 1 negative and the rest positive.
    missed = ch.cat([positive.new_zeros(1), positive.cumsum(0)])
    false_alarms = negative.sum() - ch.cat([negative.new_zeros(1), negative.cumsum(0)])
    errors = missed + false_alarms
    # Only cut between distinct scores, or tied samples would split.
    distinct = ch.cat(
        [
            ch.ones(1, dtype=ch.bool, device=scores.device),
            sorted_scores[1:] > sorted_scores[:-1],
            ch.ones(1, dtype=ch.bool, device=scores.device),
        ]
    )
    errors = ch.where(distinct, errors, ch.full_like(errors, float("inf")))
    cut = int(errors.argmin())
    if cut == 0:
        return float(sorted_scores[0]) - 1.0
    if cut == scores.numel():
        return float(sorted_scores[-1]) + 1.0
    return float(0.5 * (sorted_scores[cut - 1] + sorted_scores[cut]))

# Author: pstefanou12@
"""A Gaussian's exact mass and moments on a union of intervals.

A truncated regression with Gaussian noise needs the mean and variance of a
response given that it landed in the truncation set. On ``oracle.Intervals``
they have a formula, which replaces sampling them. Another noise distribution
would need formulas of its own.

Usage::

    phi = oracle.Intervals((-math.inf, -1.0), (2.0, math.inf))
    moments = interval_moments.gaussian_moments(phi, loc, variance, 4)
    moments.mean, moments.central[0]  # E[z | S] and Var[z | S].
"""

from collections.abc import Callable, Sequence
import dataclasses
import math

from numpy.polynomial import legendre
import torch as ch

from delphi.base import errors
from delphi.oracles import oracle
from delphi.utils import constants

# The formula subtracts nearly equal numbers on an interval that is far from
# the mean or narrow, so those are integrated numerically instead. All in sds.
# An interval is far when its nearer edge is this many sds from the mean.
_FAR = 2.0
# It is narrow when its width, times its distance from the mean if that is
# above 1, is at most this.
_NARROW_WIDTH = 2.0
# An interval is cut where the density has fallen by exp(-40) from its nearer
# edge: the rest is too small to change a float64 result.
_NEGLIGIBLE_LOG_DENSITY = 40.0
# The points and weights of the numerical integration on (-1, 1).
_LEGENDRE_NODES, _LEGENDRE_WEIGHTS = (
    ch.from_numpy(part) for part in legendre.leggauss(32)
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


def has_closed_form(phi: Callable) -> bool:
    """Whether ``gaussian_moments`` takes phi: intervals, rescaled or not."""
    if isinstance(phi, oracle.Scaled):
        return has_closed_form(phi.oracle)
    return isinstance(phi, oracle.Intervals)


def gaussian_moments(
    phi: Callable, loc: ch.Tensor, variance: ch.Tensor, order: int
) -> GaussianMoments:
    """Return the mass and moments of ``z ~ N(loc, variance)`` on phi's set.

    Args:
        phi: An ``oracle.Intervals``, or an ``oracle.Scaled`` of one.
        loc: Means, of any shape.
        variance: Variances, broadcastable to loc.
        order: The highest moment, at least 1.

    Returns:
        The moments up to order, in float64.

    Raises:
        errors.InvalidArgumentTypeError: If phi is any other set.
    """
    if isinstance(phi, oracle.Scaled):
        # The moments of scale z on the inner set, divided by scale^j.
        scale = ch.as_tensor(phi.scale, dtype=ch.float64)
        variance = ch.as_tensor(variance).double() * scale**2
        inner = gaussian_moments(phi.oracle, loc.double() * scale, variance, order)
        # The moments' orders lead, so a scale for each output broadcasts.
        orders = ch.arange(2, order + 1, dtype=ch.float64)
        powers = scale ** orders.reshape(-1, *[1] * loc.dim())
        return GaussianMoments(
            log_mass=inner.log_mass,
            mean=inner.mean / scale,
            central=inner.central / powers,
        )
    if not isinstance(phi, oracle.Intervals):
        raise errors.InvalidArgumentTypeError(
            f"exact moments need oracle.Intervals; got {type(phi).__name__}."
        )
    return _union_moments(phi.bounds, loc, variance, order)


def _union_moments(
    bounds: Sequence[tuple[float, float]],
    loc: ch.Tensor,
    variance: ch.Tensor,
    order: int,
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
    low, high = ch.tensor(bounds, dtype=ch.float64).T
    lower = (low - loc[..., None]) / sd[..., None]
    upper = (high - loc[..., None]) / sd[..., None]
    # Past _NEGLIGIBLE_LOG_DENSITY below its edge nearest the mean, an
    # interval off the mean keeps no mass a double resolves.
    near = ch.where(lower > 0.0, lower, ch.where(upper < 0.0, -upper, 0.0))
    reach = (near.pow(2) + 2.0 * _NEGLIGIBLE_LOG_DENSITY).sqrt()
    clipped_lower = ch.where(upper < 0.0, lower.clamp_min(-reach), lower)
    clipped_upper = ch.where(lower > 0.0, upper.clamp_max(reach), upper)
    middle = _finite((clipped_lower + clipped_upper) / 2.0)
    width = _finite(clipped_upper - clipped_lower)
    quadrature = (width > 0.0) & (
        (near > _FAR) | (width * middle.abs().clamp_min(1.0) <= _NARROW_WIDTH)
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
            * sum(math.comb(k, i) * about[i] * offset ** (k - i) for i in range(k + 1))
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
    half = width[..., None] / 2.0
    offsets = half * _LEGENDRE_NODES
    # The density over its value at the middle, which the clipping bounds
    # within exp(_NEGLIGIBLE_LOG_DENSITY) of one.
    density = (
        _LEGENDRE_WEIGHTS * (-middle[..., None] * offsets - 0.5 * offsets.pow(2)).exp()
    )
    total = density.sum(-1)
    log_mass = (
        total.log() + half[..., 0].log() - 0.5 * middle.pow(2) - constants.LOG_SQRT_2PI
    )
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
    log_density = -0.5 * _finite(x).pow(2) - constants.LOG_SQRT_2PI - log_mass
    return ch.where(x.isinf(), 0.0, log_density.exp())


def _finite(x: ch.Tensor) -> ch.Tensor:
    """Return x with its infinite entries zeroed."""
    return ch.where(x.isinf(), 0.0, x)

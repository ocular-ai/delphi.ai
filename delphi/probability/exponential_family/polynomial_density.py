# Author: pstefanou12@
"""The distribution ``P(p, K)`` with polynomial log-density p on the unit box.

``P(p, K; x) = exp(p(x) - psi(p, K))`` on ``K = [0, 1]^dims``, for p of
total degree at most k with no constant term, which ``psi`` absorbs.

The coefficients v are in the normalized Legendre basis of a box B, the
products ``P_V((x - lower) / (upper - lower))``, rather than the monomials
``x^V``. Both span the same polynomials, so the distributions are the same;
the basis only conditions the fit. On B the basis is orthonormal under the
uniform law, so with B the sample's bounding box the truncated likelihood's
Hessian ``Cov[T | S]`` stays near the identity, where the monomials' grows
like ``(1 / width(S))^(2k)``.

``psi`` has no closed form: it is computed by tensor-product Gauss-Legendre
quadrature, ``quadrature_nodes ** dims`` evaluations. Sampling rejects
draws from a piecewise-uniform proposal on grid cells, each bounding p on
its cell. Both costs grow exponentially in ``dims``, so this suits a few
dimensions.

Usage::

    log_density = PolynomialLogDensity(degree=4)
    density = log_density.distribution(ch.zeros(4, dtype=ch.float64), dims=1)
    draws = density.sample((1000,))
    density.log_prob(draws)
"""

import dataclasses
import functools
import math
from typing import Optional

import torch as ch
import torch.distributions.constraints
from typing_extensions import Self

from delphi.base import errors
from delphi.probability import log_density
from delphi.probability.exponential_family import exponential_family_distribution
from delphi.torchnomials import legendre

# Nodes per axis of the quadrature behind psi.
QUADRATURE_NODES = 64

# Points of the grid whose cells bound p, at most; 2^18 keeps it tens of ms.
GRID_POINTS = 2**18

# Below this expected acceptance, the proposal is abandoned.
MIN_ACCEPTANCE = 1e-4

# Largest block of proposals drawn at once.
MAX_BLOCK = 2**20


@functools.lru_cache(maxsize=32)
def _basis(degree: int, dims: int) -> legendre.Legendre:
    """Return the normalized Legendre basis of total degree ``degree``."""
    return legendre.Legendre(degree, dims, norm=True)


@functools.lru_cache(maxsize=8)
def _gauss_legendre(nodes: int) -> tuple[ch.Tensor, ch.Tensor]:
    """Return Gauss-Legendre nodes and weights for the uniform law on [0, 1].

    Golub-Welsch: the nodes are the eigenvalues of the Jacobi matrix of the
    Legendre recurrence, and each weight the squared first eigenvector entry.
    """
    j = ch.arange(1, nodes, dtype=ch.float64)
    off_diagonal = j / (4.0 * j**2 - 1.0).sqrt()
    jacobi = ch.diag(off_diagonal, 1) + ch.diag(off_diagonal, -1)
    roots, vectors = ch.linalg.eigh(jacobi)  # pylint: disable=not-callable
    return (roots + 1.0) / 2.0, vectors[0] ** 2


@dataclasses.dataclass(frozen=True)
class PolynomialLogDensity(log_density.LogDensity):
    """The polynomials of total degree at most ``degree``, as log-densities.

    Attributes:
        degree: Total degree k of p.
        lower: Lower corner of the box B the basis is orthonormal on; the
            unit box's when None.
        upper: Upper corner of B; the unit box's when None.
        quadrature_nodes: Gauss-Legendre nodes per axis behind psi.
    """

    degree: int
    lower: Optional[ch.Tensor] = None
    upper: Optional[ch.Tensor] = None
    quadrature_nodes: int = QUADRATURE_NODES

    def __post_init__(self):
        """Check the degree.

        Raises:
            ValueError: If degree is below 1.
        """
        if self.degree < 1:
            raise ValueError(f"degree must be at least 1; got {self.degree}.")

    def num_parameters(self, dims: int) -> int:
        """Return ``C(degree + dims, dims) - 1``: every term but the constant."""
        return math.comb(self.degree + dims, dims) - 1

    def adapt(self, samples: ch.Tensor) -> Self:
        """Return the model with B the samples' bounding box."""
        lower, upper = samples.min(0).values, samples.max(0).values
        # A coordinate the samples hold constant keeps the unit interval.
        flat = upper <= lower
        lower = ch.where(flat, ch.zeros_like(lower), lower)
        upper = ch.where(flat, ch.ones_like(upper), upper)
        return dataclasses.replace(self, lower=lower, upper=upper)

    def box_coordinates(self, x: ch.Tensor) -> ch.Tensor:
        """Return x mapped so that B becomes the unit box."""
        if self.lower is None or self.upper is None:
            return x
        lower, upper = self.lower.to(x), self.upper.to(x)
        return (x - lower) / (upper - lower)

    def statistic(self, x: ch.Tensor) -> ch.Tensor:
        """Return the basis at each row of x, without the constant."""
        return _basis(self.degree, x.size(-1)).basis(self.box_coordinates(x))[:, 1:]

    def distribution(
        self, theta: ch.Tensor, dims: int, **kwargs
    ) -> "PolynomialDensity":
        """Return ``P(p, K)`` for p with coefficients theta."""
        return PolynomialDensity(self, theta, dims, **kwargs)

    def axis_table(self, points: ch.Tensor, axis: int) -> ch.Tensor:
        """Return ``P_0, ..., P_degree`` at points of [0, 1] along one axis.

        Args:
            points: Coordinates on the axis, shaped (m,).
            axis: The coordinate, whose side of B maps points.

        Returns:
            Shaped (m, degree + 1).
        """
        x = points
        if self.lower is not None and self.upper is not None:
            lower, upper = self.lower[axis].to(x), self.upper[axis].to(x)
            x = (x - lower) / (upper - lower)
        return _basis(self.degree, 1).univariate(x[:, None])[:, 0, :]

    def sup_norms(self, dims: int) -> ch.Tensor:
        """Return a bound on each basis polynomial's ``max |T_V|`` on K.

        ``|P_n(s)| <= max(1, P_n(|s|))`` for the Legendre ``P_n``, which
        is increasing beyond 1, so each factor peaks where its axis's image
        of [0, 1] reaches farthest from the centre of B.
        """
        indices = _basis(self.degree, dims).multi_indices[1:]
        ends = ch.tensor([0.0, 1.0], dtype=ch.float64)
        factors = []
        # The normalized P_n is at most sqrt(2n + 1) on [-1, 1].
        inside = (2.0 * ch.arange(self.degree + 1, dtype=ch.float64) + 1.0).sqrt()
        for axis in range(dims):
            at_ends = self.axis_table(ends, axis).abs().max(0).values
            factors.append(ch.maximum(at_ends, inside))
        stacked = ch.stack(factors)
        return stacked[ch.arange(dims), indices].prod(dim=1)


def _on_grid(theta: ch.Tensor, model: PolynomialLogDensity, tables: list) -> ch.Tensor:
    """Return p at every point of a tensor-product grid.

    Contracts one axis of the dense coefficient tensor at a time, so the
    cost is ``points * (degree + 1)`` rather than ``points * terms``.

    Args:
        theta: Coefficients of the non-constant basis polynomials.
        model: The log-density model theta parameterizes.
        tables: Per axis, ``P_0, ..., P_degree`` at the grid's points on it.

    Returns:
        The values, flattened in row-major grid order.
    """
    dims = len(tables)
    indices = _basis(model.degree, dims).multi_indices.to(theta.device)
    full = ch.cat([theta.new_zeros(1), theta])
    values = theta.new_zeros((model.degree + 1,) * dims).index_put(
        tuple(indices.T), full
    )
    for table in tables:
        values = ch.tensordot(values, table.to(theta), dims=([0], [1]))
    return values.reshape(-1)


class PolynomialDensity(exponential_family_distribution.ExponentialFamilyDistribution):
    """``P(p, K)``: density proportional to ``exp(p)`` on ``[0, 1]^dims``.

    Attributes:
        log_density: The polynomial model, with its degree and basis box.
        theta: Coefficients v of p in that basis.
        dims: Number of variables.
    """

    arg_constraints: dict = {}
    has_rsample = False

    def __init__(
        self,
        log_density: PolynomialLogDensity,
        theta: ch.Tensor,
        dims: int,
        *,
        validate_args: Optional[bool] = None,
    ):
        """Initialize with the model, the coefficients and the dimension.

        Raises:
            ValueError: If theta does not have one entry per basis polynomial.
        """
        terms = log_density.num_parameters(dims)
        if theta.shape != (terms,):
            raise ValueError(
                f"degree {log_density.degree} in {dims} dimensions takes "
                f"{terms} coefficients; got theta of shape {tuple(theta.shape)}."
            )
        self.log_density = log_density
        self.theta = theta
        self.dims = dims
        self._cells: Optional[tuple[ch.Tensor, int]] = None
        super().__init__(ch.Size(), ch.Size([dims]), validate_args=validate_args)

    @property
    def support(self) -> torch.distributions.constraints.Constraint:
        """The unit box."""
        return torch.distributions.constraints.independent(
            torch.distributions.constraints.unit_interval, 1
        )

    @property
    def _natural_params(self) -> tuple[ch.Tensor]:
        """Return theta, read by torch's Bregman entropy and KL."""
        return (self.theta,)

    def _log_normalizer(self, *natural: ch.Tensor) -> ch.Tensor:
        """Return ``psi(p, K)``, by quadrature; differentiable in theta."""
        (theta,) = natural
        nodes, weights = _gauss_legendre(self.log_density.quadrature_nodes)
        tables = [self.log_density.axis_table(nodes, i) for i in range(self.dims)]
        log_weights = weights.log().to(theta)
        grid = log_weights
        for _ in range(self.dims - 1):
            grid = (grid[:, None] + log_weights).reshape(-1)
        return ch.logsumexp(_on_grid(theta, self.log_density, tables) + grid, dim=0)

    @property
    def mean_carrier_measure(self) -> float:
        """Return zero: the base measure is Lebesgue on the box."""
        return 0.0

    @property
    def log_normalizer(self) -> ch.Tensor:
        """``psi(p, K)``, the log of the normalizer."""
        return self._log_normalizer(self.theta)

    def log_prob(self, value: ch.Tensor) -> ch.Tensor:
        """Return the log density at each row of value, shaped ``(n,)``."""
        if self._validate_args:
            self._validate_sample(value)
        return self._polynomial(value) - self.log_normalizer

    def sample(self, sample_shape=ch.Size()) -> ch.Tensor:
        """Draw by rejection from a piecewise-uniform proposal on grid cells.

        A cell is drawn with probability proportional to ``exp(U_c)``, for
        ``U_c >= max p`` on it from ``_cell_bounds``, then a point uniformly
        within it, kept with probability ``exp(p(x) - U_c)``. Draws are
        exact; the acceptance, ``exp(psi) / sum_c exp(U_c) vol(c)``, is near
        one when the cells are fine against the polynomial's degree.

        Raises:
            errors.SamplingBudgetExceeded: If the acceptance is below
                ``MIN_ACCEPTANCE``.
        """
        shape = self._extended_shape(sample_shape)
        with ch.no_grad():
            bounds, cells = self._cell_bounds()
            log_mass = bounds - self.dims * math.log(cells)
            acceptance = math.exp(
                float(self.log_normalizer) - float(ch.logsumexp(log_mass, 0))
            )
            if acceptance < MIN_ACCEPTANCE:
                raise errors.SamplingBudgetExceeded(
                    f"the cell proposal accepts {acceptance:.2e} of draws: the "
                    "density is too peaked to sample on the box."
                )
            probabilities = ch.softmax(log_mass, 0)
            accepted: list[ch.Tensor] = []
            remaining = math.prod(sample_shape)
            while remaining > 0:
                block = min(int(1.2 * remaining / acceptance) + 16, MAX_BLOCK)
                index = ch.multinomial(probabilities, block, replacement=True)
                corner = ch.stack(
                    [
                        (index // cells ** (self.dims - 1 - i)) % cells
                        for i in range(self.dims)
                    ],
                    dim=1,
                )
                proposals = (
                    (corner + ch.rand(block, self.dims, dtype=ch.float64)) / cells
                ).to(self.theta)
                log_ratio = self._polynomial(proposals).double() - bounds[index]
                kept = proposals[ch.rand_like(log_ratio).log() < log_ratio]
                accepted.append(kept[:remaining])
                remaining -= accepted[-1].size(0)
            return ch.cat(accepted).reshape(shape)

    def _cell_bounds(self) -> tuple[ch.Tensor, int]:
        """Return an upper bound on p over each cell of a grid on the box.

        Each cell's bound is the largest value at its corners plus Markov's
        slack: ``|dp / dx_i| <= 2 k^2 ||p - c||`` on ``[0, 1]`` for degree
        k, so within a cell of side h, p exceeds its nearest corner by at
        most ``rho ||p - c|| <= rho r / (1 - rho)``, for ``rho = dims h
        k^2 < 1``, c the grid's midrange and r its half-range. When the
        grid is too coarse for ``rho < 1``, the one cell is the box, bound
        by ``sum |theta_V| max |T_V|``.

        Returns:
            The bounds, flattened row-major, and the cells per axis.
        """
        if self._cells is not None:
            return self._cells
        theta = self.theta.detach().double()
        degree = self.log_density.degree
        coefficient_bound = theta.abs() @ self.log_density.sup_norms(self.dims)
        points = int(GRID_POINTS ** (1.0 / self.dims) + 1e-9)
        # Beyond 64 dims k^2 cells per axis, rho is below 1/64.
        points = max(2, min(points, 64 * self.dims * degree**2 + 1))
        rho = self.dims * degree**2 / (points - 1)
        if rho >= 1.0:
            self._cells = coefficient_bound.reshape(1), 1
            return self._cells
        axis = ch.linspace(0.0, 1.0, points, dtype=ch.float64)
        tables = [self.log_density.axis_table(axis, i) for i in range(self.dims)]
        values = _on_grid(theta, self.log_density, tables)
        radius = float(values.max() - values.min()) / 2.0
        corners = values.reshape((points,) * self.dims)
        for i in range(self.dims):
            corners = ch.maximum(
                corners.narrow(i, 0, points - 1), corners.narrow(i, 1, points - 1)
            )
        bounds = corners.reshape(-1) + rho * radius / (1.0 - rho)
        self._cells = ch.minimum(bounds, coefficient_bound), points - 1
        return self._cells

    def _polynomial(self, x: ch.Tensor) -> ch.Tensor:
        """Return ``p(x) = v . T(x)`` at each row of x."""
        return self.log_density.statistic(x).to(self.theta) @ self.theta

    @staticmethod
    def calc_suff_stat(log_density: PolynomialLogDensity, x: ch.Tensor) -> ch.Tensor:
        """Return the model's basis at x, without the constant."""
        return log_density.statistic(x)

    @staticmethod
    def to_natural(theta: ch.Tensor) -> ch.Tensor:
        """Return theta: the coefficients are already natural."""
        return theta

    @staticmethod
    def to_canonical(theta: ch.Tensor) -> ch.Tensor:
        """Return theta: the coefficients are already canonical."""
        return theta

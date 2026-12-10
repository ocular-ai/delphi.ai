# Author: pstefanou12@
"""Exponential series density on the unit box.

The density is ``exp(p(x)) / Z`` on ``[0, 1]^dims`` for a polynomial
``p = theta . T`` of total degree at most ``degree``, where ``T`` is the
normalized shifted Legendre basis without its constant term. Every
polynomial log-density of that degree is one of these, up to the constant,
which the normalizer absorbs.

``Z`` has no closed form. Its log is computed by tensor-product
Gauss-Legendre quadrature, ``quadrature_nodes ** dims`` evaluations, and
sampling rejects draws from a piecewise-uniform proposal on grid cells,
each bounding ``p`` on its cell.
Both costs grow exponentially in ``dims``, so this suits a few dimensions.

Usage::

    series = ExponentialSeries(degree=4, theta=ch.zeros(4), dims=1)
    draws = series.sample((1000,))
    log_density = series.log_prob(draws)
"""

import functools
import math
from typing import Optional

import torch as ch
import torch.distributions.constraints

from delphi.base import errors
from delphi.probability.exponential_family import exponential_family_distribution
from delphi.torchnomials import legendre

# Nodes per axis of the quadrature behind the normalizer.
QUADRATURE_NODES = 64

# Points of the grid whose cells bound p, at most; 2^18 keeps it tens of ms.
GRID_POINTS = 2**18

# Below this expected acceptance, rejection from the uniform is abandoned.
MIN_ACCEPTANCE = 1e-4

# Largest block of uniform proposals drawn at once.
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


def _on_grid(theta: ch.Tensor, degree: int, dims: int, table: ch.Tensor) -> ch.Tensor:
    """Return ``theta . T`` at every point of a tensor-product grid.

    Contracts one axis of the dense coefficient tensor at a time, so the
    cost is ``points * (degree + 1)`` rather than ``points * terms``.

    Args:
        theta: Coefficients of the non-constant basis polynomials.
        degree: Total degree of the basis.
        dims: Number of variables.
        table: ``P_0, ..., P_degree`` at the grid's points along one axis,
            shaped ``(points per axis, degree + 1)``.

    Returns:
        The values, flattened in row-major grid order.
    """
    indices = _basis(degree, dims).multi_indices.to(theta.device)
    full = ch.cat([theta.new_zeros(1), theta])
    values = theta.new_zeros((degree + 1,) * dims).index_put(tuple(indices.T), full)
    table = table.to(theta)
    for _ in range(dims):
        values = ch.tensordot(values, table, dims=([0], [1]))
    return values.reshape(-1)


class ExponentialSeries(exponential_family_distribution.ExponentialFamilyDistribution):
    """Density proportional to ``exp(theta . T(x))`` on ``[0, 1]^dims``.

    ``T`` is the normalized shifted Legendre basis of total degree 1 to
    ``degree``, so theta has ``C(degree + dims, dims) - 1`` entries.

    Attributes:
        degree: Total degree of the log-density.
        theta: Coefficients of the basis polynomials.
        dims: Number of variables.
        quadrature_nodes: Gauss-Legendre nodes per axis behind the normalizer.
    """

    arg_constraints: dict = {}
    has_rsample = False

    def __init__(
        self,
        degree: int,
        theta: ch.Tensor,
        dims: int,
        *,
        quadrature_nodes: int = QUADRATURE_NODES,
        validate_args: Optional[bool] = None,
    ):  # pylint: disable=too-many-arguments
        """Initialize with degree, natural parameter theta and dimension.

        Raises:
            ValueError: If theta does not have one entry per basis polynomial.
        """
        terms = math.comb(degree + dims, dims) - 1
        if theta.shape != (terms,):
            raise ValueError(
                f"degree {degree} in {dims} dimensions takes {terms} "
                f"coefficients; got theta of shape {tuple(theta.shape)}."
            )
        self.degree = degree
        self.theta = theta
        self.dims = dims
        self.quadrature_nodes = quadrature_nodes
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
        """Return ``log Z``, by quadrature; differentiable in theta."""
        (theta,) = natural
        nodes, weights = _gauss_legendre(self.quadrature_nodes)
        table = _basis(self.degree, 1).univariate(nodes[:, None])[:, 0, :]
        log_weights = weights.log().to(theta)
        grid = log_weights
        for _ in range(self.dims - 1):
            grid = (grid[:, None] + log_weights).reshape(-1)
        return ch.logsumexp(
            _on_grid(theta, self.degree, self.dims, table) + grid, dim=0
        )

    @property
    def mean_carrier_measure(self) -> float:
        """Return zero: the base measure is Lebesgue on the box."""
        return 0.0

    @property
    def log_normalizer(self) -> ch.Tensor:
        """``log Z``, the log of the normalizer."""
        return self._log_normalizer(self.theta)

    def log_prob(self, value: ch.Tensor) -> ch.Tensor:
        """Return the log density at each row of value, shaped ``(n,)``."""
        if self._validate_args:
            self._validate_sample(value)
        statistic = self.calc_suff_stat(self.degree, value).to(self.theta)
        return statistic @ self.theta - self.log_normalizer

    def sample(self, sample_shape=ch.Size()) -> ch.Tensor:
        """Draw by rejection from a piecewise-uniform proposal on grid cells.

        A cell is drawn with probability proportional to ``exp(U_c)``, for
        ``U_c >= max p`` on it from ``_cell_bounds``, then a point uniformly
        within it, kept with probability ``exp(p(x) - U_c)``. Draws are
        exact; the acceptance, ``Z / sum_c exp(U_c) vol(c)``, is near one
        when the cells are fine against the polynomial's degree.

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
        """Return an upper bound on ``p`` over each cell of a grid on the box.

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
        indices = _basis(self.degree, self.dims).multi_indices[1:]
        sup_norms = (2.0 * indices.double() + 1.0).sqrt().prod(dim=1)
        coefficient_bound = theta.abs() @ sup_norms
        points = int(GRID_POINTS ** (1.0 / self.dims) + 1e-9)
        # Beyond 64 dims k^2 cells per axis, rho is below 1/64.
        points = max(2, min(points, 64 * self.dims * self.degree**2 + 1))
        rho = self.dims * self.degree**2 / (points - 1)
        if rho >= 1.0:
            self._cells = coefficient_bound.reshape(1), 1
            return self._cells
        axis = ch.linspace(0.0, 1.0, points, dtype=ch.float64)
        table = _basis(self.degree, 1).univariate(axis[:, None])[:, 0, :]
        values = _on_grid(theta, self.degree, self.dims, table)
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
        """Return ``p(x) = theta . T(x)`` at each row of x."""
        return self.calc_suff_stat(self.degree, x).to(self.theta) @ self.theta

    @staticmethod
    def calc_suff_stat(degree: int, x: ch.Tensor) -> ch.Tensor:
        """Return the normalized Legendre basis at x, without the constant."""
        return _basis(degree, x.size(-1)).basis(x)[:, 1:]

    @staticmethod
    def to_natural(theta: ch.Tensor) -> ch.Tensor:
        """Return theta: the coefficients are already natural."""
        return theta

    @staticmethod
    def to_canonical(theta: ch.Tensor) -> ch.Tensor:
        """Return theta: the coefficients are already canonical."""
        return theta

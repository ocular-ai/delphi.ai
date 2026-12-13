# Author: pstefanou12@
"""Shifted Legendre polynomials on the unit box, normalized or not.

The shifted polynomials ``P_n(2x - 1)`` are orthogonal under the uniform law
on ``[0, 1]``, with ``||P_n||^2 = 1 / (2n + 1)`` and ``|P_n| <= 1`` there.
Normalizing multiplies each by ``sqrt(2n + 1)``, which makes the basis
orthonormal under the uniform law on ``[0, 1]^dims``.

Usage::

    legendre = Legendre(degree=10, dims=2, norm=True)
    legendre.fit(samples)
    values = legendre(points)
"""

import torch as ch
import torch.distributions

from delphi.torchnomials import polynomial


class Legendre(polynomial.ProductPolynomial):
    """Shifted Legendre polynomials over a total-degree basis on [0, 1]^dims.

    Attributes:
        norm: Each polynomial divided by its norm under the weight.
    """

    def __init__(self, degree: int, dims: int = 1, norm: bool = False):
        """Initialize an unfit Legendre polynomial.

        Args:
            degree: Maximum total degree.
            dims: Number of variables.
            norm: Normalize each polynomial under the uniform law.

        Raises:
            ValueError: If degree is negative or dims is not positive.
        """
        super().__init__(degree, dims)
        self.norm = norm

    def univariate(self, x: ch.Tensor) -> ch.Tensor:
        """Return ``P_0, ..., P_degree`` at every coordinate of every row.

        Runs Bonnet's recurrence ``j P_j = (2j - 1) t P_{j-1} - (j - 1)
        P_{j-2}`` at ``t = 2x - 1``, which is stable since ``|P_j| <= 1``.

        Args:
            x: Batch of shape ``(n, dims)``, or ``(n,)`` when dims is one.

        Returns:
            Tensor of shape ``(n, dims, degree + 1)``.
        """
        t = 2.0 * self._as_batch(x) - 1.0
        raw = t.new_empty((*t.shape, self.degree + 1))
        raw[..., 0] = 1.0
        if self.degree >= 1:
            raw[..., 1] = t
        for j in range(2, self.degree + 1):
            raw[..., j] = (
                (2 * j - 1) * t * raw[..., j - 1] - (j - 1) * raw[..., j - 2]
            ) / j
        if not self.norm:
            return raw
        return raw * self._raw_squared_norms().rsqrt().to(raw)

    def univariate_squared_norms(self) -> ch.Tensor:
        """Return ``||P_j||^2``: one when normalized, else ``1 / (2j + 1)``."""
        if self.norm:
            return ch.ones(self.degree + 1, dtype=ch.float64)
        return self._raw_squared_norms()

    def _raw_squared_norms(self) -> ch.Tensor:
        """Return ``1 / (2j + 1)``, the squared norms before normalizing."""
        return 1.0 / (2.0 * ch.arange(self.degree + 1, dtype=ch.float64) + 1.0)

    def weight(self) -> torch.distributions.Distribution:
        """Return the uniform law on ``[0, 1]`` in every coordinate."""
        zeros = ch.zeros(self.dims, dtype=ch.float64)
        return torch.distributions.Independent(
            torch.distributions.Uniform(zeros, ch.ones_like(zeros)), 1
        )

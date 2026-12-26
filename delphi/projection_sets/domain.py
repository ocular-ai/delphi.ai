# Author: pstefanou12@
"""A parameter's domain, entered by a fraction-to-boundary step.

Usage::

    domain_set = domain.DomainSet(theta_before_step, model_constraints)
    theta = domain_set.project(theta_after_step)
"""

from collections.abc import Callable

import torch as ch

from delphi.projection_sets import projection_set


class DomainSet(projection_set.ProjectionSet):
    """The points a constraint map leaves unchanged, anchored at the last one.

    A point outside moves to halfway along the segment from the anchor to
    where that segment leaves the domain, the fraction-to-boundary rule of
    interior-point and Newton methods: a point on the boundary is
    degenerate, and its draws overflow. This is not the Euclidean
    projection.

    Attributes:
        constraints: Maps a point to its nearest point of the domain.
    """

    def __init__(
        self,
        anchor: ch.Tensor,
        constraints: Callable[[ch.Tensor], ch.Tensor],
        bisection_steps: int = 30,
    ):
        """Initialize the set.

        Args:
            anchor: The point before the step, which projections fall back
                toward.
            constraints: Maps a point to its nearest point of the domain.
            bisection_steps: Halvings locating where a segment leaves the
                domain.
        """
        super().__init__(anchor, bisection_steps=bisection_steps)
        self.constraints = constraints

    def contains(self, weight: ch.Tensor) -> bool:
        """Return whether weight is finite and the constraints barely move it."""
        if not bool(ch.isfinite(weight).all()):
            return False
        moved = float((self.constraints(weight) - weight).abs().max())
        return moved <= 1e-6 * (1.0 + float(weight.abs().max()))

    def project(self, weight: ch.Tensor) -> ch.Tensor:
        """Return weight, or the point halfway from the anchor to the edge.

        Args:
            weight: The point after the step.

        Returns:
            weight if it lies in the domain; else the point halfway from the
            anchor to where the segment toward weight leaves the domain; the
            anchor if weight is not finite; and the constraints' clamp of
            weight if the anchor itself lies outside.
        """
        weight = weight.detach()
        if self.contains(weight):
            return weight
        if not self.contains(self.anchor):
            return self.constraints(weight)
        if not bool(ch.isfinite(weight).all()):
            return self.anchor
        inside, outside = 0.0, 1.0
        for _ in range(self.bisection_steps):
            middle = (inside + outside) / 2.0
            if self.contains(self.along(weight, middle)):
                inside = middle
            else:
                outside = middle
        return self.along(weight, inside / 2.0)

    def along(self, weight: ch.Tensor, fraction: float) -> ch.Tensor:
        """Return the point that fraction of the way from the anchor to weight."""
        # Exact at fraction 0, unlike the base's (1 - f) a + f w, and the
        # gamma shape pair's separation test is sensitive to that rounding.
        return self.anchor + fraction * (weight - self.anchor)

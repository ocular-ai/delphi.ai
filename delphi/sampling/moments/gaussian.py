# Author: pstefanou12@
"""Estimators of Gaussian moments conditioned on a truncation set."""

import abc
from collections.abc import Callable

import torch as ch

from delphi.sampling.moments import base

# Draws per sample a GaussianRejectionSampler may take to collect
# min_accepted; a sample whose survival mass is below
# min_accepted / MAX_DRAWS_PER_SAMPLE keeps what it has.
MAX_DRAWS_PER_SAMPLE = 1_000_000


class GaussianSampler(abc.ABC):
    """Estimates moments of ``z ~ N(loc, noise_var)`` conditioned on ``z in S``.

    A truncated regression loss reads its gradient and Hessian from these
    moments, so another estimator, such as importance sampling or a closed
    form for intervals, replaces rejection sampling without changing the loss.
    """

    @abc.abstractmethod
    def moments(
        self,
        loc: ch.Tensor,
        noise_var: ch.Tensor,
        phi: Callable,
        second_moment: bool = False,
        fourth_moment: bool = False,
    ) -> base.ConditionalMoments:
        """Return the conditional moments at each row of loc.

        Args:
            loc: Means, shaped (n, k).
            noise_var: Noise variance, broadcastable to (k,).
            phi: Truncation oracle over latents shaped (n, m, k), returning
                a mask or a survival probability.
            second_moment: Also estimate ``E[z^2 | S]``.
            fourth_moment: Also estimate ``E[z^2 | S]``, ``E[z^3 | S]`` and
                ``E[z^4 | S]``.
        """


class UntruncatedGaussianMoments(GaussianSampler):
    """The exact moments of ``z ~ N(loc, noise_var)``, ignoring phi.

    A loss's Hessian at these is the curvature without truncation, which
    bounds the truncated one above.
    """

    def moments(
        self,
        loc: ch.Tensor,
        noise_var: ch.Tensor,
        phi: Callable,
        second_moment: bool = False,
        fourth_moment: bool = False,
    ) -> base.ConditionalMoments:
        del phi
        mean = loc.double()
        var = ch.as_tensor(noise_var, dtype=ch.float64).expand_as(mean)
        second = mean.pow(2) + var
        return base.ConditionalMoments(
            mass=ch.ones_like(loc),
            mean=mean,
            second_moment=second if second_moment or fourth_moment else None,
            third_moment=mean.pow(3) + 3.0 * mean * var if fourth_moment else None,
            fourth_moment=(
                mean.pow(4) + 6.0 * mean.pow(2) * var + 3.0 * var.pow(2)
                if fourth_moment
                else None
            ),
        )


class GaussianRejectionSampler(GaussianSampler):
    """Rejection-samples each row until phi keeps enough draws.

    A fixed number of draws leaves a sample phi rarely admits with no kept
    draw, whose conditional mean then reads as zero and biases a gradient.
    Rows short of ``min_accepted`` draw again, each round sized from the
    slowest row's acceptance rate. A phi returning a survival probability
    keeps each draw with that probability.

    Attributes:
        num_samples: Draws per row in the first round.
        min_accepted: Kept draws each row collects, up to
            ``MAX_DRAWS_PER_SAMPLE`` draws.
    """

    def __init__(self, num_samples: int = 1000, min_accepted: int = 10):
        """Initialize the sampler.

        Args:
            num_samples: Draws per row in the first round.
            min_accepted: Kept draws each row collects.
        """
        self.num_samples = num_samples
        self.min_accepted = min_accepted

    def moments(
        self,
        loc: ch.Tensor,
        noise_var: ch.Tensor,
        phi: Callable,
        second_moment: bool = False,
        fourth_moment: bool = False,
    ) -> base.ConditionalMoments:
        n = loc.size(0)
        accepted, drawn = ch.zeros(n, 1), ch.zeros(n, 1)
        orders = 4 if fourth_moment else 2 if second_moment else 1
        totals = ch.zeros(orders, *loc.shape, dtype=ch.float64)
        rows, block = ch.arange(n), self.num_samples
        while rows.numel() > 0:
            z = loc[rows, None, :] + noise_var.sqrt() * ch.randn(
                rows.numel(), block, loc.size(1)
            )
            kept = phi(z).reshape(rows.numel(), block, 1)
            kept = ch.bernoulli(kept) if kept.is_floating_point() else kept.float()
            accepted[rows] += kept.sum(1)
            drawn[rows] += block
            for order in range(orders):
                totals[order, rows] += (kept * z.pow(order + 1)).sum(1).double()
            short = (accepted[rows, 0] < self.min_accepted) & (
                drawn[rows, 0] < MAX_DRAWS_PER_SAMPLE
            )
            rows = rows[short]
            if rows.numel() > 0:
                rate = float((accepted[rows] / drawn[rows]).min().clamp_min(1e-4))
                needed = float((self.min_accepted - accepted[rows]).max()) / rate
                block = int(
                    min(
                        needed + 1,
                        max(base.MAX_DRAWS_PER_ROUND // rows.numel(), 1),
                        MAX_DRAWS_PER_SAMPLE - float(drawn[rows].max()),
                    )
                )
        raw = list(totals / accepted.double().clamp_min(1.0))
        raw += [None] * (4 - orders)
        return base.ConditionalMoments(
            mass=accepted / drawn,
            mean=raw[0],
            second_moment=raw[1],
            third_moment=raw[2],
            fourth_moment=raw[3],
        )

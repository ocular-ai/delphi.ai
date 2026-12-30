# Author: pstefanou12@
"""Estimating conditional moments of latents given a truncation set.

The samplers draw from torch's default generator, which a model forks from
its own generator while it trains (``delphi.sampling.rng.fork``).
"""

import abc
from collections.abc import Callable
import dataclasses
from typing import Optional, cast

import torch as ch
from torch.nn import functional

from delphi.stats.truncated import interval_moments

# Draws per sample a GaussianRejectionSampler may take to collect
# min_accepted; a sample whose survival mass is below
# min_accepted / MAX_DRAWS_PER_SAMPLE keeps what it has.
MAX_DRAWS_PER_SAMPLE = 1_000_000
# Caps one round's draws across the batch, bounding its memory.
MAX_DRAWS_PER_ROUND = 10_000_000


@dataclasses.dataclass(frozen=True)
class ConditionalMoments:
    """Per-sample moments of Gaussian latents given the truncation set.

    Attributes:
        mass: Estimated ``P(z in S)``, shaped (n, 1).
        mean: ``E[z | S]`` in float64, shaped (n, k); zero where no draw was
            kept.
        second_moment: ``E[z^2 | S]`` per coordinate in float64, or None if
            not requested.
        third_moment: ``E[z^3 | S]``, as second_moment.
        fourth_moment: ``E[z^4 | S]``, as second_moment.
        central: ``E[(z - E[z | S])^j | S]`` for j from 2 to the highest
            order requested, stacked first, in place of the raw moments
            above from a sampler that knows them; else None.
        log_mass: ``log P(z in S)``, from a sampler that knows it where mass
            underflows; else None.
    """

    mass: ch.Tensor
    mean: ch.Tensor
    second_moment: Optional[ch.Tensor] = None
    third_moment: Optional[ch.Tensor] = None
    fourth_moment: Optional[ch.Tensor] = None
    central: Optional[ch.Tensor] = None
    log_mass: Optional[ch.Tensor] = None

    def variance(self) -> ch.Tensor:
        """Return ``Var[z | S]``; needs the second moment."""
        if self.central is not None:
            return self.central[0]
        return cast(ch.Tensor, self.second_moment) - self.mean.pow(2)

    def mean_square_covariance(self) -> ch.Tensor:
        """Return ``Cov[z, z^2 | S]``; needs the third moment."""
        if self.central is not None:
            return self.central[1] + 2.0 * self.mean * self.central[0]
        second = cast(ch.Tensor, self.second_moment)
        return cast(ch.Tensor, self.third_moment) - self.mean * second

    def square_variance(self) -> ch.Tensor:
        """Return ``Var[z^2 | S]``; needs the fourth moment."""
        if self.central is not None:
            var, third, fourth = self.central[:3]
            mean = self.mean
            return fourth + 4.0 * mean * third + 4.0 * mean.pow(2) * var - var.pow(2)
        second = cast(ch.Tensor, self.second_moment)
        return cast(ch.Tensor, self.fourth_moment) - second.pow(2)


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
    ) -> ConditionalMoments:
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

    def covariance(
        self,
        loc: ch.Tensor,
        noise_var: ch.Tensor,
        phi: Callable,
        squares: bool = False,
    ) -> ch.Tensor:
        """Return ``Cov[z | S]`` at each row of loc, across the outputs.

        By default from ``moments``, for a set that truncates every output on
        its own: outputs are then independent given S. A sampler that takes
        a set of several outputs jointly overrides it.

        Args:
            loc: As ``moments``.
            noise_var: As ``moments``.
            phi: As ``moments``.
            squares: Return ``Cov[(z, z^2) | S]`` instead.

        Returns:
            The covariances in float64, shaped (n, k, k), or (n, 2k, 2k)
            with the squares after the k outputs.
        """
        moments = self.moments(
            loc, noise_var, phi, second_moment=True, fourth_moment=squares
        )
        variance = ch.diag_embed(moments.variance())
        if not squares:
            return variance
        cross = ch.diag_embed(moments.mean_square_covariance())
        square = ch.diag_embed(moments.square_variance())
        return ch.cat([ch.cat([variance, cross], -1), ch.cat([cross, square], -1)], -2)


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
    ) -> ConditionalMoments:
        del phi
        mean = loc.double()
        var = ch.as_tensor(noise_var, dtype=ch.float64).expand_as(mean)
        second = mean.pow(2) + var
        return ConditionalMoments(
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


class ClosedFormGaussianSampler(GaussianSampler):
    """The exact moments on a union of intervals.

    phi must satisfy ``interval_moments.has_closed_form``.
    """

    def moments(
        self,
        loc: ch.Tensor,
        noise_var: ch.Tensor,
        phi: Callable,
        second_moment: bool = False,
        fourth_moment: bool = False,
    ) -> ConditionalMoments:
        order = 4 if fourth_moment else 2 if second_moment else 1
        variance = ch.as_tensor(noise_var, dtype=ch.float64).expand_as(loc)
        exact = interval_moments.gaussian_moments(phi, loc, variance, order)
        return ConditionalMoments(
            mass=exact.log_mass.exp(),
            mean=exact.mean,
            central=exact.central,
            log_mass=exact.log_mass,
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
    ) -> ConditionalMoments:
        orders = 4 if fourth_moment else 2 if second_moment else 1

        def power_sums(z: ch.Tensor, kept: ch.Tensor, rows: ch.Tensor) -> ch.Tensor:
            del rows
            sums = [(kept * z.pow(order + 1)).sum(1) for order in range(orders)]
            return ch.stack(sums, 1)

        totals, accepted, drawn = self._kept_sums(loc, noise_var, phi, power_sums)
        raw: list[Optional[ch.Tensor]] = list(
            (totals / accepted.double().clamp_min(1.0)[..., None]).unbind(1)
        )
        raw += [None] * (4 - orders)
        return ConditionalMoments(
            mass=accepted / drawn,
            mean=cast(ch.Tensor, raw[0]),
            second_moment=raw[1],
            third_moment=raw[2],
            fourth_moment=raw[3],
        )

    def covariance(
        self,
        loc: ch.Tensor,
        noise_var: ch.Tensor,
        phi: Callable,
        squares: bool = False,
    ) -> ch.Tensor:
        """Return the kept draws' covariance, which phi may couple."""

        def product_sums(z: ch.Tensor, kept: ch.Tensor, rows: ch.Tensor) -> ch.Tensor:
            # Centered at the untruncated mean, so a large loc cancels exactly.
            center = loc[rows, None, :]
            values = z - center
            if squares:
                values = ch.cat([values, values * (z + center) - noise_var], -1)
            # A leading one also sums the values themselves.
            values = functional.pad(values, (1, 0), value=1.0)
            return (kept * values).mT @ values

        totals, accepted, _ = self._kept_sums(loc, noise_var, phi, product_sums)
        means = totals / accepted.double().clamp_min(1.0)[..., None]
        mean = means[:, 0, 1:]
        return means[:, 1:, 1:] - mean[:, :, None] * mean[:, None, :]

    def _kept_sums(
        self,
        loc: ch.Tensor,
        noise_var: ch.Tensor,
        phi: Callable,
        summarize: Callable[[ch.Tensor, ch.Tensor, ch.Tensor], ch.Tensor],
    ) -> tuple[ch.Tensor, ch.Tensor, ch.Tensor]:
        """Draw until each row keeps enough; return its sums and counts.

        Args:
            loc: As ``moments``.
            noise_var: As ``moments``.
            phi: As ``moments``.
            summarize: Maps one round's draws, shaped (m, b, k), which were
                kept, shaped (m, b, 1), and their m rows of loc to each
                row's sums over the kept draws, shaped (m, ...).

        Returns:
            The sums over all rounds in float64, shaped (n, ...), then the
            kept and total draws, each shaped (n, 1).
        """
        n = loc.size(0)
        accepted, drawn = ch.zeros(n, 1), ch.zeros(n, 1)
        totals: Optional[ch.Tensor] = None
        rows, block = ch.arange(n), self.num_samples
        while totals is None or rows.numel() > 0:
            z = loc[rows, None, :] + noise_var.sqrt() * ch.randn(
                rows.numel(), block, loc.size(1)
            )
            kept = phi(z).reshape(rows.numel(), block, 1)
            kept = ch.bernoulli(kept) if kept.is_floating_point() else kept.float()
            accepted[rows] += kept.sum(1)
            drawn[rows] += block
            sums = summarize(z, kept.to(z.dtype), rows).double()
            if totals is None:
                totals = ch.zeros(n, *sums.shape[1:], dtype=ch.float64)
            totals[rows] += sums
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
                        max(MAX_DRAWS_PER_ROUND // rows.numel(), 1),
                        MAX_DRAWS_PER_SAMPLE - float(drawn[rows].max()),
                    )
                )
        return totals, accepted, drawn


@dataclasses.dataclass(frozen=True)
class LatentNoise:
    """A symmetric noise law ``e`` of a latent-variable classifier.

    The label is ``1{h + e >= 0}``; the loss reads the score
    ``s(e) = -d/de log f(e)``, whose conditional means give its gradient.

    Attributes:
        cdf: The CDF F.
        log_cdf: log F, accurate in the lower tail.
        icdf: The inverse of F.
        score: The score s.
    """

    cdf: Callable[[ch.Tensor], ch.Tensor]
    log_cdf: Callable[[ch.Tensor], ch.Tensor]
    icdf: Callable[[ch.Tensor], ch.Tensor]
    score: Callable[[ch.Tensor], ch.Tensor]


GAUSSIAN_NOISE = LatentNoise(
    # ndtr computes (1 + erf) / 2, which underflows to 0 below -8.3.
    cdf=lambda e: ch.special.log_ndtr(e).exp(),  # pylint: disable=not-callable
    log_cdf=ch.special.log_ndtr,
    icdf=ch.special.ndtri,
    score=lambda e: e,
)
LOGISTIC_NOISE = LatentNoise(
    cdf=ch.sigmoid,
    log_cdf=functional.logsigmoid,
    icdf=ch.logit,
    score=lambda e: ch.tanh(e / 2.0),
)


@dataclasses.dataclass(frozen=True)
class LabelMoments:
    """Per-label quantities of latents ``z = h + e`` given the truncation set.

    Column c holds label c: for a scalar latent the half-line ``z < 0`` for
    0 and ``z >= 0`` for 1, for a latent vector the region ``argmax z = c``.

    Attributes:
        mass: ``P(z in S, label c)``, shaped (n, C), in float64.
        score: ``E[s(e) | z in S, label c]``, shaped (n, C, q) for a latent
            of q coordinates, in float64; zero where the label keeps no mass.
    """

    mass: ch.Tensor
    score: ch.Tensor


class LatentSampler(abc.ABC):
    """Estimates ``LabelMoments`` of a latent at each row of loc.

    A truncated classification loss reads its value, gradient and Fisher
    information from these, so a closed form for intervals replaces Monte
    Carlo without changing the loss.
    """

    @abc.abstractmethod
    def label_moments(
        self, loc: ch.Tensor, noise: LatentNoise, phi: Callable
    ) -> LabelMoments:
        """Return the per-label moments at each row of loc.

        Args:
            loc: Latent means h, shaped (n, 1).
            noise: The noise law of e.
            phi: Truncation oracle over latents shaped (n, m, 1), returning
                a mask or a survival probability.
        """


class StratifiedLatentSampler(LatentSampler):
    """Draws each label's latents from its own half-line, by inverse CDF.

    Sampling ``e`` given the label exactly leaves only phi to Monte Carlo,
    so a label of small mass is estimated as well as a large one, and the
    draws are stratified over the label's quantiles. A phi returning a
    survival probability weights each draw by it.

    Attributes:
        num_samples: Draws per row and label.
    """

    def __init__(self, num_samples: int = 200):
        """Initialize the sampler.

        Args:
            num_samples: Draws per row and label.
        """
        self.num_samples = num_samples

    def label_moments(
        self, loc: ch.Tensor, noise: LatentNoise, phi: Callable
    ) -> LabelMoments:
        chunk = max(MAX_DRAWS_PER_ROUND // (2 * self.num_samples), 1)
        parts = [
            self._chunk_moments(rows, noise, phi)
            for rows in loc.detach().double().split(chunk)
        ]
        return LabelMoments(
            mass=ch.cat([part.mass for part in parts]),
            score=ch.cat([part.score for part in parts]),
        )

    def _chunk_moments(
        self, loc: ch.Tensor, noise: LatentNoise, phi: Callable
    ) -> LabelMoments:
        n, m = loc.size(0), self.num_samples
        # Label 0 is e < -h. By symmetry, label 1's -e is e conditioned
        # below h, which keeps both quantile draws accurate in the tails.
        label_mass = noise.cdf(ch.cat([-loc, loc], dim=1))
        strata = (
            ch.arange(m, dtype=ch.float64) + ch.rand(n, 2, m, dtype=ch.float64)
        ) / m
        quantile = (strata * label_mass[..., None]).clamp_min(ch.finfo(ch.float64).tiny)
        noise_draws = (
            noise.icdf(quantile) * ch.tensor([1.0, -1.0], dtype=ch.float64)[:, None]
        )
        latents = (loc[..., None] + noise_draws).reshape(n, 2 * m, 1)
        weight = phi(latents).reshape(n, 2, m).double()
        kept = weight.sum(-1)
        score = (weight * noise.score(noise_draws)).sum(-1)
        return LabelMoments(
            mass=label_mass * kept / m,
            score=ch.where(kept > 0, score / kept.clamp_min(1e-300), 0.0)[..., None],
        )


class GumbelSampler(abc.ABC):
    """Estimates ``LabelMoments`` of Gumbel latents at each row of loc.

    The latent is ``z = h + g`` for i.i.d. standard Gumbel g, labeled
    ``argmax z``; the score is ``s(g) = 1 - exp(-g)``.
    """

    @abc.abstractmethod
    def label_moments(self, loc: ch.Tensor, phi: Callable) -> LabelMoments:
        """Return the per-label moments at each row of loc.

        Args:
            loc: Logits h, shaped (n, K).
            phi: Truncation oracle over latents shaped (n, m, K), returning
                a mask or a survival probability.
        """


class StratifiedGumbelSampler(GumbelSampler):
    """Draws each label's latents given that label wins, exactly.

    Given ``argmax z = c``, ``exp(-g_c)`` is ``p_c E_c`` and each other
    ``exp(-g_a)`` is ``p_a E_c + E_a``, for p the softmax and i.i.d.
    ``E ~ Exp(1)``. So only phi is left to Monte Carlo, and a label of small
    mass is estimated as well as a large one. Each E is drawn by inverse CDF,
    Latin-hypercube stratified over the draws. A phi returning a survival
    probability weights each draw by it.

    Attributes:
        num_samples: Draws per row and label.
    """

    def __init__(self, num_samples: int = 200):
        """Initialize the sampler.

        Args:
            num_samples: Draws per row and label.
        """
        self.num_samples = num_samples

    def label_moments(self, loc: ch.Tensor, phi: Callable) -> LabelMoments:
        classes = loc.size(1)
        chunk = max(MAX_DRAWS_PER_ROUND // (classes**2 * self.num_samples), 1)
        parts = [
            self._chunk_moments(rows, phi)
            for rows in loc.detach().double().split(chunk)
        ]
        return LabelMoments(
            mass=ch.cat([part.mass for part in parts]),
            score=ch.cat([part.score for part in parts]),
        )

    def _chunk_moments(self, loc: ch.Tensor, phi: Callable) -> LabelMoments:
        (n, classes), m = loc.shape, self.num_samples
        log_prob = ch.log_softmax(loc, dim=1)
        shape = (n, classes, m, classes)
        strata = ch.rand(shape).argsort(dim=2) + ch.rand(shape, dtype=ch.float64)
        exponential = -ch.log((strata / m).clamp_min(ch.finfo(ch.float64).tiny))
        own = ch.eye(classes, dtype=ch.bool)[:, None]
        winner = (exponential * own).sum(-1, keepdim=True)
        exp_neg_noise = log_prob[:, None, None, :].exp() * winner + ch.where(
            own, 0.0, exponential
        )
        latents = loc[:, None, None, :] - ch.log(exp_neg_noise)
        weight = phi(latents.reshape(n, classes * m, classes))
        weight = weight.reshape(n, classes, m).double()
        kept = weight.sum(-1, keepdim=True)
        score = (weight[..., None] * (1.0 - exp_neg_noise)).sum(2)
        return LabelMoments(
            mass=log_prob.exp() * kept[..., 0] / m,
            score=ch.where(kept > 0, score / kept.clamp_min(1e-300), 0.0),
        )

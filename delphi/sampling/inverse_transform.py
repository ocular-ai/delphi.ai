# Author: pstefanou12@
"""Inverse transform sampling from a distribution restricted to a box."""

from typing import Optional, Union

import torch as ch
import torch.distributions

from delphi.configs.sampling import inverse_transform as inverse_transform_configs


def box_mass(
    dist: torch.distributions.Distribution,
    config: inverse_transform_configs.InverseTransformSamplingConfig,
) -> ch.Tensor:
    """Return the box's mass under a distribution with independent coordinates.

    Args:
        dist: Distribution with a coordinatewise CDF.
        config: The box.

    Returns:
        The mass ``prod(F(upper) - F(lower))``, a scalar.
    """
    low, high = _cdf_bounds(dist, config)
    return (high - low).prod()


def inverse_transform_sample(
    dist: torch.distributions.Distribution,
    num_samples: int,
    config: inverse_transform_configs.InverseTransformSamplingConfig,
    generator: Optional[ch.Generator] = None,
) -> tuple[ch.Tensor, ch.Tensor]:
    """Draw exactly from a box by inverting the CDF on ``[F(lower), F(upper)]``.

    Every draw lands in the box, so there is no rejection, but the
    coordinates must be independent.

    Args:
        dist: Distribution with a coordinatewise CDF and its inverse.
        num_samples: Number of samples to return.
        config: The box.
        generator: The source of the draws; None draws from torch's default
            generator.

    Returns:
        Tuple of (samples shaped ``(num_samples,) + batch_shape +
        event_shape``, the box's mass).
    """
    low, high = _cdf_bounds(dist, config)
    shape = ch.Size([num_samples]) + dist.batch_shape + dist.event_shape
    uniform = ch.rand(shape, dtype=low.dtype, device=low.device, generator=generator)
    # Families like the Gumbel reject the CDF's endpoints 0 and 1 themselves.
    finfo = ch.finfo(low.dtype)
    level = (low + (high - low) * uniform).clamp(finfo.tiny, 1.0 - finfo.eps)
    return dist.icdf(level), (high - low).prod()


def _cdf_bounds(
    dist: torch.distributions.Distribution,
    config: inverse_transform_configs.InverseTransformSamplingConfig,
) -> tuple[ch.Tensor, ch.Tensor]:
    """Return the CDF at the box's corners."""
    return _cdf_at(dist, config.lower), _cdf_at(dist, config.upper)


def _cdf_at(
    dist: torch.distributions.Distribution, bound: Union[ch.Tensor, float]
) -> ch.Tensor:
    """Return the CDF at a bound, 0 at ``-inf`` and 1 at ``inf``.

    Infinite bounds are filled in rather than evaluated, since families like
    the Gumbel validate the CDF's argument against their support.
    """
    bound = ch.as_tensor(bound, dtype=ch.get_default_dtype())
    finite = ch.isfinite(bound)
    value = dist.cdf(ch.where(finite, bound, ch.zeros_like(bound)))
    return ch.where(finite, value, (bound > 0).to(value.dtype))

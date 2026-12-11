# Author: pstefanou12@
"""The base of distributions conditioned on a set."""

from collections.abc import Callable, Mapping, Sequence
import enum
import math
from typing import Any, Optional, Union, cast

import torch as ch
import torch.distributions

from delphi.base import errors
from delphi.configs import base
from delphi.configs.sampling import inverse_transform as inverse_transform_configs
from delphi.configs.sampling import rejection as rejection_configs
from delphi.sampling import inverse_transform, rejection


class Sampler(str, enum.Enum):
    """The samplers a truncated family can support."""

    REJECTION = "rejection"
    INVERSE_TRANSFORM = "inverse_transform"


SamplerConfig = Union[
    rejection_configs.RejectionSamplingConfig,
    inverse_transform_configs.InverseTransformSamplingConfig,
]

# Each sampler's name and the config its hyperparameters override.
SAMPLER_CONFIGS: Mapping[Sampler, type[SamplerConfig]] = {
    Sampler.REJECTION: rejection_configs.RejectionSamplingConfig,
    Sampler.INVERSE_TRANSFORM: inverse_transform_configs.InverseTransformSamplingConfig,
}


class Truncated(torch.distributions.Distribution):
    """A distribution conditioned on a set, mixed into a family's class.

    A family subclasses Truncated and its untruncated class, in that order,
    so ``Normal(Truncated, exponential_family.normal.Normal)`` is a normal
    conditioned on phi. ``sample`` draws with the sampler named at
    construction, from those the family lists in ``samplers``:

    - ``Sampler.REJECTION``: any set; the mass is estimated from acceptance.
    - ``Sampler.INVERSE_TRANSFORM``: an axis-aligned box given by the sampler's
      config, for families with independent coordinates and a CDF; exact,
      with an exact mass.

    Attributes:
        samplers: The samplers the family supports.
        phi: Set oracle, returning a boolean mask over a batch of samples.
        sampler: The sampler ``sample`` uses.
        hyperparameters: The sampler's config.
    """

    samplers: tuple[Sampler, ...] = (Sampler.REJECTION,)

    def __init__(
        self,
        phi: Optional[Callable],
        *args: Any,
        sampler: Union[Sampler, str] = Sampler.REJECTION,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
        **kwargs: Any,
    ):
        """Initialize the truncation, then the family with the rest.

        Args:
            phi: Set oracle, returning a boolean mask over a batch of
                samples. May be None with ``Sampler.INVERSE_TRANSFORM``, whose box
                is then the set.
            *args: The family's arguments.
            sampler: The sampler ``sample`` uses, one of ``samplers``, as a
                ``Sampler`` or its value.
            hyperparameters: Overrides of the sampler's config, as a mapping
                or a config.
            generator: The source of ``sample``'s draws; None draws from
                torch's default generator.
            **kwargs: The family's keyword arguments.

        Raises:
            errors.InvalidArgumentValueError: If the family does not support
                sampler, or phi is None for a sampler that needs it.
        """
        sampler = Sampler(sampler)
        if sampler not in self.samplers:
            raise errors.InvalidArgumentValueError(
                f"{type(self).__name__} supports the samplers "
                f"{[s.value for s in self.samplers]}; got {sampler.value!r}."
            )
        if phi is None and sampler != Sampler.INVERSE_TRANSFORM:
            raise errors.InvalidArgumentValueError(
                f"the {sampler.value!r} sampler needs phi."
            )
        super().__init__(*args, **kwargs)
        self._family_args = args
        self._family_kwargs = kwargs
        self.sampler = sampler
        self.hyperparameters: SamplerConfig = base.resolve(
            SAMPLER_CONFIGS[sampler], hyperparameters
        )
        self.phi = phi or self._in_box
        self.generator = generator
        self._mass: Optional[float] = None
        if isinstance(
            self.hyperparameters,
            inverse_transform_configs.InverseTransformSamplingConfig,
        ):
            self._mass = float(
                inverse_transform.box_mass(self.untruncated(), self.hyperparameters)
            )

    @property
    def mass(self) -> Optional[float]:
        """``P(x in S)`` under the untruncated family, or None if unknown.

        Exact for ``Sampler.INVERSE_TRANSFORM``; for ``Sampler.REJECTION``, estimated by
        the last draw.
        """
        return self._mass

    def untruncated(self) -> torch.distributions.Distribution:
        """Return the family without the truncation."""
        family = next(c for c in type(self).__mro__ if not issubclass(c, Truncated))
        return cast(
            torch.distributions.Distribution,
            family(*self._family_args, **self._family_kwargs),
        )

    def sample(self, sample_shape: Sequence[int] = ()) -> ch.Tensor:
        """Draw samples inside the set with the chosen sampler.

        Args:
            sample_shape: Leading shape of the draws.

        Returns:
            Samples shaped ``sample_shape + batch_shape + event_shape``.

        Raises:
            errors.SamplingBudgetExceeded: If rejection sampling finds the
                set has almost no mass.
        """
        num_samples = ch.Size(sample_shape).numel()
        if self.sampler == Sampler.INVERSE_TRANSFORM:
            draws = self.inverse_transform_sample(num_samples)
        else:
            draws = self.rejection_sample(num_samples)
        return draws.reshape(*sample_shape, *draws.shape[1:])

    def rejection_sample(self, num_samples: int) -> ch.Tensor:
        """Draw from the untruncated family, keeping draws inside the set.

        Args:
            num_samples: Number of samples to return.

        Returns:
            Samples shaped (num_samples, ...).
        """
        samples, mass = rejection.rejection_sample(
            self.untruncated(),
            self.phi,
            num_samples,
            self._rejection_config(),
            generator=self.generator,
        )
        self._mass = float(mass)
        return samples[:num_samples]

    def inverse_transform_sample(self, num_samples: int) -> ch.Tensor:
        """Draw exactly from the sampler's box by inverse CDF.

        Args:
            num_samples: Number of samples to return.

        Returns:
            Samples shaped (num_samples, ...).
        """
        samples, mass = inverse_transform.inverse_transform_sample(
            self.untruncated(), num_samples, self._box(), generator=self.generator
        )
        self._mass = float(mass)
        return samples

    def log_prob(self, value: ch.Tensor) -> ch.Tensor:
        """Return the truncated log density: ``log p - log P(S)`` on the set.

        Outside the set it is ``-inf``. With ``Sampler.REJECTION`` and no draw yet,
        the mass is first estimated from ``mass_samples`` accepted draws.

        Args:
            value: Samples, shaped as the family's ``log_prob`` takes them.

        Returns:
            The log density, shaped as the family's.
        """
        if self._mass is None:
            self.rejection_sample(self._rejection_config().mass_samples)
        log_prob = super().log_prob(value)
        inside = self.phi(value)
        # phi masks per sample, and a family's log_prob may sum coordinates.
        while inside.dim() > log_prob.dim():
            inside = inside.all(-1)
        return ch.where(inside, log_prob - math.log(cast(float, self._mass)), -math.inf)

    def _rejection_config(self) -> rejection_configs.RejectionSamplingConfig:
        """Return the rejection config, the default under another sampler."""
        if isinstance(self.hyperparameters, rejection_configs.RejectionSamplingConfig):
            return self.hyperparameters
        return rejection_configs.RejectionSamplingConfig()

    def _box(self) -> inverse_transform_configs.InverseTransformSamplingConfig:
        """Return the inverse-transform box."""
        if not isinstance(
            self.hyperparameters,
            inverse_transform_configs.InverseTransformSamplingConfig,
        ):
            raise errors.InvalidArgumentTypeError(
                "inverse transform sampling needs its sampler config."
            )
        return self.hyperparameters

    def _in_box(self, x: ch.Tensor) -> ch.Tensor:
        """Return whether each sample lies in the inverse-transform box."""
        box = self._box()
        inside = (x >= ch.as_tensor(box.lower)) & (x <= ch.as_tensor(box.upper))
        coordinates = len(self.batch_shape) + len(self.event_shape)
        if coordinates == 0:
            return inside
        return inside.flatten(start_dim=inside.dim() - coordinates).all(-1)

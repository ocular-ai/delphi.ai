# Author: pstefanou12@
"""The base of distributions conditioned on a set."""

from collections.abc import Callable, Sequence
from typing import Any, Optional

import torch as ch
import torch.distributions

from delphi.configs.sampling import rejection as rejection_configs
import delphi.oracle
from delphi.sampling import rejection


class Truncated(torch.distributions.Distribution):
    """A distribution conditioned on a set, mixed into a family's class.

    A family subclasses Truncated and its untruncated class, in that order,
    so ``Normal(Truncated, exponential_family.normal.Normal)`` is a normal
    conditioned on phi. ``sample`` is the public API: it picks a technique
    through ``_technique``, rejection by default, which a family overrides
    when it can sample a set exactly. The density, CDF and moments of the
    truncated law need the set's mass, so they raise rather than return the
    untruncated parent's.

    Attributes:
        phi: Set oracle, returning a boolean mask over a batch of samples.
        hyperparameters: The rejection sampling limits.
    """

    has_rsample = False

    def __init__(
        self,
        phi: Callable,
        *args: Any,
        hyperparameters: Optional[dict] = None,
        **kwargs: Any,
    ):
        """Initialize the truncation, then the family with the rest.

        Args:
            phi: Set oracle, returning a boolean mask over a batch of samples.
            *args: The family's arguments.
            hyperparameters: Overrides of ``RejectionSamplingConfig``.
            **kwargs: The family's keyword arguments.
        """
        self.phi = phi
        self.hyperparameters = rejection_configs.RejectionSamplingConfig(
            **(hyperparameters or {})
        )
        self._mass: Optional[float] = None
        super().__init__(*args, **kwargs)

    @property
    def mass(self) -> Optional[float]:
        """``P(x in S)`` under the untruncated family, from the last draw."""
        return self._mass

    def sample(self, sample_shape: Sequence[int] = ()) -> ch.Tensor:
        """Draw samples inside the set.

        Args:
            sample_shape: Leading shape of the draws.

        Returns:
            Samples shaped ``sample_shape + batch_shape + event_shape``.

        Raises:
            errors.SamplingBudgetExceeded: If rejection sampling finds the
                set has almost no mass.
        """
        draws = self._technique()(ch.Size(sample_shape).numel())
        return draws.reshape(*sample_shape, *draws.shape[1:])

    def _technique(self) -> Callable[[int], ch.Tensor]:
        """Return the technique ``sample`` uses for this set."""
        return self.rejection_sample

    def rejection_sample(self, num_samples: int) -> ch.Tensor:
        """Draw from the untruncated family, keeping draws inside the set.

        Works for any set and estimates the mass from the acceptance rate.

        Args:
            num_samples: Number of samples to return.

        Returns:
            Samples shaped (num_samples, ...).
        """
        samples, mass = rejection.rejection_sample(
            super().sample, self.phi, num_samples, self.hyperparameters
        )
        self._mass = float(mass)
        return samples[:num_samples]

    def inverse_cdf_sample(self, num_samples: int) -> ch.Tensor:
        """Draw exactly from a box by inverse CDF, and set the exact mass.

        Needs phi to be a ``delphi.oracle.Box`` and a family whose
        coordinates are independent, with a CDF and its inverse.

        Args:
            num_samples: Number of samples to return.

        Returns:
            Samples shaped (num_samples, ...).

        Raises:
            TypeError: If phi is not a ``delphi.oracle.Box``.
        """
        if not isinstance(self.phi, delphi.oracle.Box):
            raise TypeError(
                f"inverse CDF sampling needs a delphi.oracle.Box; got {self.phi!r}."
            )
        low = super().cdf(self.phi.lower)
        high = super().cdf(self.phi.upper)
        uniform = ch.rand(
            self._extended_shape(ch.Size([num_samples])),
            dtype=low.dtype,
            device=low.device,
        )
        self._mass = float((high - low).prod())
        return super().icdf(low + (high - low) * uniform)

    def rsample(self, sample_shape: Sequence[int] = ()) -> ch.Tensor:
        """Raise: neither technique is reparameterized."""
        raise NotImplementedError("a truncated distribution has no rsample.")

    def log_prob(self, value: ch.Tensor) -> ch.Tensor:
        """Raise: the truncated density needs the set's mass."""
        raise NotImplementedError("log_prob of a truncated distribution.")

    def cdf(self, value: ch.Tensor) -> ch.Tensor:
        """Raise: the truncated CDF needs the set's mass."""
        raise NotImplementedError("cdf of a truncated distribution.")

    def icdf(self, value: ch.Tensor) -> ch.Tensor:
        """Raise: the truncated inverse CDF needs the set's mass."""
        raise NotImplementedError("icdf of a truncated distribution.")

    def entropy(self) -> ch.Tensor:
        """Raise: the truncated entropy needs the set's mass."""
        raise NotImplementedError("entropy of a truncated distribution.")

    @property
    def mean(self) -> ch.Tensor:
        """Raise: the truncated mean needs the set's mass."""
        raise NotImplementedError("mean of a truncated distribution.")

    @property
    def variance(self) -> ch.Tensor:
        """Raise: the truncated variance needs the set's mass."""
        raise NotImplementedError("variance of a truncated distribution.")

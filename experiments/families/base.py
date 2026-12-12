# Author: pstefanou12@
"""The interface a distribution family implements to join the experiments.

A family builds the scenarios for its configs, delphi's estimator for them,
and the closed-form baselines it supports; methods and metrics see a fit
only through its canonical parameters, a mapping from names to tensors.
Adding a family is one module implementing ``Family`` and an entry in the
runner's registry.

Usage::

    from experiments.families import normal

    family = normal.Normal()
    scenario = family.scenario(scenario_config)
    sample = family.draw(scenario, 1000, generator)
    family.naive(sample.samples)
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from typing import TYPE_CHECKING, Any, Optional, Protocol

import torch as ch
import torch.distributions

if TYPE_CHECKING:
    from delphi.datasets import synthetic
    from experiments.configs import base

Parameters = Mapping[str, ch.Tensor]


@dataclasses.dataclass(frozen=True)
class Scenario:
    """A target distribution and the set truncating it.

    Attributes:
        config: The config the scenario was built from.
        truth: The untruncated target.
        phi: Membership oracle of the truncation set.
        alpha: The set's survival mass under the target.
    """

    config: base.ScenarioConfig
    truth: torch.distributions.Distribution
    phi: synthetic.Oracle
    alpha: float


class Family(Protocol):
    """A distribution family: its scenarios, estimator and baselines."""

    def scenario(self, config: base.ScenarioConfig) -> Scenario:
        """Return the scenario a config describes."""

    def draw(
        self, scenario: Scenario, num_samples: int, generator: ch.Generator
    ) -> synthetic.TruncatedSample:
        """Return a truncated sample of the scenario's target."""

    def estimator(
        self,
        scenario: Scenario,
        hyperparameters: Mapping[str, Any],
        generator: ch.Generator,
    ) -> Any:
        """Return delphi's estimator for the scenario, unfitted."""

    def parameters(self, distribution: torch.distributions.Distribution) -> Parameters:
        """Return a distribution's canonical parameters."""

    def distribution(self, parameters: Parameters) -> torch.distributions.Distribution:
        """Return the distribution canonical parameters describe."""

    def unstandardize(
        self, parameters: Parameters, loc: ch.Tensor, scale: ch.Tensor
    ) -> Parameters:
        """Map parameters fit to ``(x - loc) / scale`` back to x's units."""

    def naive(self, samples: ch.Tensor) -> Parameters:
        """Return the MLE that ignores the truncation."""

    def exact_mle(self, scenario: Scenario, samples: ch.Tensor) -> Optional[Parameters]:
        """Return the truncated MLE from the exact NLL, or None without one."""

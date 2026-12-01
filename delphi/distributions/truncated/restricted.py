# Author: pstefanou12@
"""Any distribution conditioned on a set."""

from collections.abc import Callable
from typing import Optional

import torch.distributions

from delphi.distributions.truncated.base import Truncated


class Restricted(Truncated):
    """Any torch distribution conditioned on a set, sampled by rejection.

    For a distribution whose family has no subclass of its own, including
    the ``delphi.exponential_family`` ones.
    """

    def __init__(
        self,
        dist: torch.distributions.Distribution,
        phi: Callable,
        validate_args: Optional[bool] = None,
    ):
        """Initialize the restricted distribution.

        Args:
            dist: Distribution to truncate.
            phi: Set oracle, returning a boolean mask over a batch (n, d).
            validate_args: Whether to validate arguments, as in torch.
        """
        super().__init__(dist, phi, validate_args=validate_args)

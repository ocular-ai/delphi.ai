# Author: pstefanou12@
"""Configuration model for the truncated multivariate normal distribution."""

from typing import Optional

import pydantic

from delphi.configs.distributions.truncated import exponential_family


class TruncatedMultivariateNormalConfig(
    exponential_family.TruncatedExponentialFamilyDistributionConfig
):
    """Configuration for truncated multivariate normal distributions.

    Attributes:
        eigenvalue_lower_bound: Minimum eigenvalue enforced during the
            negative-definite cone projection of the precision matrix T.
        covariance_matrix_lr: Optional separate learning rate for the
            covariance matrix parameter; falls back to lr when None. Newton
            has no learning rate and rejects it.
    """

    eigenvalue_lower_bound: float = pydantic.Field(default=1e-2, gt=0.0)
    covariance_matrix_lr: Optional[float] = pydantic.Field(default=None, gt=0.0)

    @pydantic.model_validator(mode="after")
    def check_covariance_rate(self) -> "TruncatedMultivariateNormalConfig":
        """Reject a separate rate for Newton, which solves for all parameters."""
        if self.covariance_matrix_lr is not None and self._newton_options():
            raise ValueError("Newton takes no covariance_matrix_lr.")
        return self

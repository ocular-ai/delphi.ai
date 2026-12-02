# Author: pstefanou12@
"""Configuration for rejection sampling."""

import pydantic


class RejectionSamplingConfig(pydantic.BaseModel):
    """Configuration for ``delphi.sampling.rejection.rejection_sample``.

    Attributes:
        min_acceptance: The acceptance rate below which sampling gives up; a
            distribution putting so little mass on the set would otherwise
            run for hours instead of failing.
        block_acceptance_floor: Floor on the acceptance rate the next block
            is sized from, so a run of rejections cannot ask for an
            unbounded draw.
        max_block: Cap on one block, as a multiple of the samples asked for.
        mass_samples: Accepted draws a truncated distribution collects to
            estimate the set's mass when ``log_prob`` needs it before any
            draw.
    """

    min_acceptance: float = pydantic.Field(default=1e-4, gt=0.0, le=1.0)
    block_acceptance_floor: float = pydantic.Field(default=1e-3, gt=0.0, le=1.0)
    max_block: int = pydantic.Field(default=100, ge=1)
    mass_samples: int = pydantic.Field(default=10_000, ge=1)

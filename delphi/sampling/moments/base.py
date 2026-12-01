# Author: pstefanou12@
"""Result containers and draw budgets shared by the moment samplers."""

import dataclasses
from typing import Optional

import torch as ch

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
    """

    mass: ch.Tensor
    mean: ch.Tensor
    second_moment: Optional[ch.Tensor] = None
    third_moment: Optional[ch.Tensor] = None
    fourth_moment: Optional[ch.Tensor] = None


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

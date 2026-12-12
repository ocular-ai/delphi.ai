# Author: pstefanou12@
"""Scores of a fit against the truth and against the exact MLE.

``kl`` is KL(truth || fit). Each parameter gets its error from the truth,
in the 2-norm for a vector and the Frobenius and spectral norms for a
matrix. ``kl_to_reference`` is KL(exact MLE || fit), which isolates the
optimization error from the statistical error both share.

Usage::

    from experiments import metrics

    row = metrics.score(family, truth, fit_parameters, reference)
"""

import math
from typing import Optional

import torch as ch
import torch.distributions.kl

from experiments.families import base


def _kl(family: base.Family, p: base.Parameters, q: base.Parameters) -> float:
    divergence = torch.distributions.kl.kl_divergence(
        family.distribution(p), family.distribution(q)
    )
    return float(divergence.sum())


def parameter_errors(
    estimate: base.Parameters, truth: base.Parameters
) -> dict[str, float]:
    """Return each parameter's distance from the truth."""
    errors: dict[str, float] = {}
    for name, value in truth.items():
        difference = estimate[name].double() - value.double()
        errors[f"{name}_error"] = float(difference.norm())
        if difference.dim() == 2:
            errors[f"{name}_error_spectral"] = float(
                ch.linalg.matrix_norm(difference, ord=2)  # pylint: disable=not-callable
            )
    return errors


def score(
    family: base.Family,
    truth: base.Parameters,
    estimate: Optional[base.Parameters],
    reference: Optional[base.Parameters],
) -> dict[str, float]:
    """Return the metrics of an estimate; empty when the method was skipped.

    Args:
        family: The family, which turns parameters into distributions.
        truth: The target's parameters.
        estimate: The fit's parameters, or None.
        reference: The exact MLE's parameters, or None.
    """
    if estimate is None:
        return {}
    row = {"kl": _kl(family, truth, estimate), **parameter_errors(estimate, truth)}
    row["kl_to_reference"] = (
        math.nan if reference is None else _kl(family, reference, estimate)
    )
    return row

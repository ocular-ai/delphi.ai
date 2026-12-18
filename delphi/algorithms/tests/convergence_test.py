# Author: pstefanou12@
"""Decisions from fixed measurements, independent of the Newton solve."""

import math

import pytest

from delphi.algorithms.convergence import StopCriterion, check_decrement
from delphi.base.errors import InvalidArgumentValueError
from delphi.optim.newton import NewtonDiagnostics


@pytest.mark.parametrize(
    "value, threshold, met", [(0, 0, True), (1, 1, True), (2, 1, False)]
)
def test_decrement_boundary(value, threshold, met):
    status = check_decrement(NewtonDiagnostics(value, 3, False), threshold)
    assert status.converged is met
    assert status.criterion is StopCriterion.DECREMENT
    assert (status.value, status.steps, status.tolerance) == (value, 3, threshold)
    assert "after 3 steps" in str(status)


def test_repaired_curvature_cannot_certify_convergence():
    status = check_decrement(NewtonDiagnostics(0, 1, True), 1)
    assert not status.converged
    assert "deferred" in str(status)


@pytest.mark.parametrize("value", [math.nan, math.inf, -1])
def test_invalid_tolerance(value):
    with pytest.raises(InvalidArgumentValueError):
        check_decrement(NewtonDiagnostics(0, 1, False), value)

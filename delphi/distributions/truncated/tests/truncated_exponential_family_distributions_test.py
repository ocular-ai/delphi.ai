# Author: pstefanou12@
"""Tests for the step rule shared by the truncated exponential families."""

import math

import pytest
import torch as ch

from delphi.distributions.truncated import truncated_exponential

# The exponential's natural parameter is -rate, so its domain is theta < 0.
_START = ch.tensor([-1.0])


def _model() -> truncated_exponential.TruncatedExponential:
    return truncated_exponential.TruncatedExponential(lambda z: z[:, 0] > 0.0)


def test_a_step_inside_the_domain_is_kept():
    end = ch.tensor([-0.5])
    assert ch.equal(_model()._interior_step(_START, end), end)


def test_a_step_leaving_the_domain_stops_halfway_to_its_edge():
    # The segment from -1 to 1 leaves the domain at its midpoint, 0.
    kept = _model()._interior_step(_START, ch.tensor([1.0]))
    assert float(kept) == pytest.approx(-0.5, abs=1e-5)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_non_finite_step_is_skipped(bad):
    assert ch.equal(_model()._interior_step(_START, ch.tensor([bad])), _START)

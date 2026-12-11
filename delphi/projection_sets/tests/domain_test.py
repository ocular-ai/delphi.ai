# Author: pstefanou12@
"""Tests for the domain set's fraction-to-boundary projection."""

import math

import pytest
import torch as ch

from delphi.projection_sets import domain


def _negative(theta: ch.Tensor) -> ch.Tensor:
    """Clamp onto theta < 0, as the exponential's natural parameter is."""
    return theta.clamp(max=-1e-6)


def _domain_set(bisection_steps: int = 30) -> domain.DomainSet:
    return domain.DomainSet(ch.tensor([-1.0]), _negative, bisection_steps)


def test_contains_the_points_the_constraints_leave_unchanged():
    assert _domain_set().contains(ch.tensor([-0.5]))
    assert not _domain_set().contains(ch.tensor([0.5]))
    assert not _domain_set().contains(ch.tensor([math.nan]))


def test_a_point_inside_the_domain_is_kept():
    end = ch.tensor([-0.5])
    assert ch.equal(_domain_set().project(end), end)


def test_a_point_outside_stops_halfway_to_the_edge():
    # The segment from -1 to 1 leaves the domain at its midpoint, 0.
    kept = _domain_set().project(ch.tensor([1.0]))
    assert float(kept) == pytest.approx(-0.5, abs=1e-5)


def test_fewer_bisections_locate_the_edge_more_coarsely():
    # The segment from -1 to 2 leaves at 1/3; two halvings place it in
    # [1/4, 1/2], and the step keeps half of 1/4.
    kept = _domain_set(bisection_steps=2).project(ch.tensor([2.0]))
    assert float(kept) == pytest.approx(-0.625)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_non_finite_point_falls_back_to_the_anchor(bad):
    assert ch.equal(_domain_set().project(ch.tensor([bad])), ch.tensor([-1.0]))


def test_an_anchor_outside_the_domain_clamps_the_point():
    domain_set = domain.DomainSet(ch.tensor([1.0]), _negative)
    assert float(domain_set.project(ch.tensor([2.0]))) == pytest.approx(-1e-6)

# Author: pstefanou12@
"""Tests for the step rule shared by the truncated exponential families."""

import math

import pytest
import torch as ch
import torch.distributions

from delphi.distributions.truncated import truncated_exponential
from delphi.distributions.truncated.tests import helpers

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


def test_a_newton_step_keeps_the_domain():
    ch.manual_seed(0)
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > 0.0,
        hyperparameters={"optimizer": "newton"},
        generator=ch.Generator().manual_seed(0),
    )
    model.fit(torch.distributions.Exponential(1.0).sample([1000, 1]))
    optimizer = model.required_optimizer
    # A tiny curvature makes the step from rate 5 overshoot past rate 0.
    optimizer.hessian = lambda flat: ch.full((1, 1), 1e-9, dtype=flat.dtype)
    with ch.no_grad():
        model.theta.fill_(-5.0)
    batch = next(iter(model.train_loader_))

    def closure() -> ch.Tensor:
        optimizer.zero_grad()
        loss = model.compute_loss(batch).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    assert -5.0 < float(model.theta.detach()) < 0.0


def test_newton_stops_on_the_boundary_of_a_binding_projection():
    ch.manual_seed(0)
    sample = torch.distributions.Exponential(1.0).sample([20000, 1])
    model = truncated_exponential.TruncatedExponential(
        lambda z: z[:, 0] > 1.0,
        hyperparameters={"optimizer": "newton", "min_radius": 0.01, "max_phases": 1},
        generator=ch.Generator().manual_seed(0),
    )
    model.fit(sample[sample[:, 0] > 1.0][:5000])
    assert model.procedure.final.metrics["projections"] > 0
    helpers.assert_newton_converged(model)

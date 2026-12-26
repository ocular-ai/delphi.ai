# Author: pstefanou12@
"""Tests for L1 regression under a hinge constraint."""

import math

import pytest
import torch as ch

from delphi.algorithms import (
    constrained_regression,
    convergence,
    multiplier_search,
)
from delphi.configs.algorithms import constrained_regression as constrained_configs
from delphi.torchnomials import hermite


def _basis_values(seed: int) -> tuple[ch.Tensor, ch.Tensor]:
    """Return the rows of a set to learn and of its population.

    The population is N(0, I) in the plane and the set the unit disc
    centered at (0.5, 0). Each of the 2000 rows holds the Hermite polynomials
    of degree at most 4 at one draw.

    Args:
        seed: Seed of the draws.

    Returns:
        The rows of draws inside the disc, and of draws from the population.
    """
    generator = ch.Generator().manual_seed(seed)
    basis = hermite.Hermite(4, 2, prob=True, norm=True)
    draws = ch.randn(20000, 2, dtype=ch.float64, generator=generator)
    center = ch.tensor([0.5, 0.0], dtype=ch.float64)
    inside = (draws - center).norm(dim=1) <= 1.0
    population = ch.randn(2000, 2, dtype=ch.float64, generator=generator)
    return basis.basis(draws[inside][:2000]), basis.basis(population)


@pytest.mark.parametrize("rho", [1e-2, 1e-4])
def test_solution_is_feasible(rho):
    positive, reference = _basis_values(seed=0)
    regression = constrained_regression.ConstrainedRegression(
        hyperparameters={"rho": rho}
    ).fit(positive, reference)
    values = positive @ regression.coef_
    assert regression.converged_
    assert float((1.0 - values).clamp_min(0.0).mean()) <= rho * (1.0 + 1e-6)
    assert float((values >= 1.0 - math.sqrt(rho)).double().mean()) >= 1.0 - math.sqrt(
        rho
    )


def test_no_feasible_perturbation_lowers_the_objective():
    rho = 1e-2
    positive, reference = _basis_values(seed=1)
    regression = constrained_regression.ConstrainedRegression(
        hyperparameters={"rho": rho, "multiplier_tolerance": 1e-9}
    ).fit(positive, reference)
    solution = regression.coef_
    best = float((reference @ solution).abs().mean())
    assert abs(regression.objective_ - best) < 1e-9
    generator = ch.Generator().manual_seed(2)
    for scale in (1e-3, 1e-2, 1e-1):
        for _ in range(50):
            candidate = solution + scale * ch.randn(
                solution.shape, dtype=ch.float64, generator=generator
            )
            shortfall = float((1.0 - positive @ candidate).clamp_min(0.0).mean())
            if shortfall <= rho:
                assert float((reference @ candidate).abs().mean()) >= best - 1e-9


def test_solving_in_float32_is_rejected():
    """Its rounding error exceeds the gap the solver must reach."""
    with pytest.raises(ValueError, match="float64"):
        constrained_regression.ConstrainedRegression(
            hyperparameters={"dtype": "float32"}
        )


def test_column_mismatch_raises():
    regression = constrained_regression.ConstrainedRegression()
    with pytest.raises(ValueError, match="columns"):
        regression.fit(ch.ones(4, 3), ch.ones(4, 2))


@pytest.mark.parametrize(
    "positive,reference,match",
    [
        (ch.ones(0, 2), ch.ones(4, 2), "positive"),
        (ch.ones(4, 2), ch.ones(4), "reference"),
    ],
    ids=["empty", "vector"],
)
def test_bad_rows_raise(positive, reference, match):
    with pytest.raises(ValueError, match=match):
        constrained_regression.ConstrainedRegression().fit(positive, reference)


def test_float32_rows_are_solved_in_float64_and_returned_in_float32():
    """The rows' dtype is the caller's; the solve's dtype is the config's."""
    positive, reference = _basis_values(seed=0)
    regression = constrained_regression.ConstrainedRegression(
        hyperparameters={"rho": 1e-2}
    ).fit(positive.float(), reference.float())
    exact = constrained_regression.ConstrainedRegression(
        hyperparameters={"rho": 1e-2}
    ).fit(positive.float().double(), reference.float().double())
    assert regression.coef_.dtype == ch.float32
    assert ch.equal(regression.coef_, exact.coef_.float())


def test_the_l1_config_is_composed_not_inherited():
    config = constrained_configs.ConstrainedRegressionConfig(
        l1={"tolerance": 1e-6, "iterations": 40}
    )
    assert config.l1.tolerance == 1e-6 and config.l1.iterations == 40
    assert not hasattr(config, "tolerance")
    assert config.iterations == 1


def test_each_phase_is_one_solve_and_records_the_inner_diagnostics():
    positive, reference = _basis_values(seed=0)
    regression = constrained_regression.ConstrainedRegression(
        hyperparameters={"rho": 1e-2}
    ).fit(positive, reference)
    procedure = regression.procedure
    assert isinstance(
        regression.trainer.phase_policy, multiplier_search.MultiplierSearch
    )
    assert procedure.converged
    assert procedure.phase_convergence.criterion is convergence.StopCriterion.MODEL
    assert all(phase.iterations == 1 for phase in procedure.phases)
    assert procedure.series("inner_converged") == [True] * len(procedure.phases)
    assert all(gap < 1e-8 for gap in procedure.series("inner_gap"))
    assert all(n > 0 for n in procedure.series("inner_iterations"))
    assert procedure.series("multiplier")[0] == pytest.approx(1.0 / 1e-2)
    assert "inner_primal_residual" in procedure.final.metrics


def test_the_solve_budget_counts_the_first_solve():
    positive, reference = _basis_values(seed=0)
    regression = constrained_regression.ConstrainedRegression(
        hyperparameters={"rho": 1e-2, "max_solves": 1}
    ).fit(positive, reference)
    assert len(regression.procedure.phases) == 1
    assert not regression.converged_
    assert regression.procedure.limit is not None


def test_inner_solves_at_their_limit_are_used_and_reported():
    positive, reference = _basis_values(seed=0)
    regression = constrained_regression.ConstrainedRegression(
        hyperparameters={"rho": 1e-2, "l1": {"iterations": 2}}
    ).fit(positive, reference)
    phases = regression.procedure.phases
    assert len(phases) > 1
    assert phases[0].metrics["inner_converged"] is False
    assert regression.trainer.phase_policy.failures == len(phases)
    assert regression.coef_ is not None

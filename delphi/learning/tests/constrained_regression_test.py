# Author: pstefanou12@
"""Tests for L1 regression under a hinge constraint."""

import math
import warnings

import pytest
import torch as ch
import torch.distributions

from delphi.algorithms import convergence, multiplier_search
from delphi.configs.learning import constrained_regression as constrained_configs
from delphi.learning import constrained_regression, l1_regression
from delphi.torchnomials import hermite


def _basis_values(seed: int) -> tuple[ch.Tensor, ch.Tensor]:
    """Return a degree-4 basis at 2000 disc positives and 2000 N(0, I) draws."""
    ch.manual_seed(seed)
    basis = hermite.Hermite(4, 2, prob=True, norm=True)
    normal = torch.distributions.MultivariateNormal(
        ch.zeros(2, dtype=ch.float64), ch.eye(2, dtype=ch.float64)
    )
    population = normal.sample((20000,))
    inside = (population - ch.tensor([0.5, 0.0], dtype=ch.float64)).norm(dim=1) <= 1.0
    return basis.basis(population[inside][:2000]), basis.basis(normal.sample((2000,)))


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


def test_float32_is_rejected():
    with pytest.raises(ValueError, match="float64"):
        constrained_regression.ConstrainedRegression(
            hyperparameters={"dtype": "float32"}
        )


def test_column_mismatch_raises():
    regression = constrained_regression.ConstrainedRegression()
    with pytest.raises(ValueError, match="columns"):
        regression.fit(ch.ones(4, 3), ch.ones(4, 2))


def test_l1_fields_reach_each_solve(monkeypatch):
    seen = []
    fit = l1_regression.L1Regression.fit

    def recording_fit(self, *args):
        seen.append(self.hyperparameters.tolerance)
        return fit(self, *args)

    monkeypatch.setattr(l1_regression.L1Regression, "fit", recording_fit)
    positive, reference = _basis_values(seed=0)
    constrained_regression.ConstrainedRegression(
        hyperparameters={"l1": {"tolerance": 1e-6}}
    ).fit(positive, reference)
    assert seen and all(tolerance == 1e-6 for tolerance in seen)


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


def test_coefficients_keep_the_rows_dtype():
    positive, reference = _basis_values(seed=0)
    regression = constrained_regression.ConstrainedRegression(
        hyperparameters={"rho": 1e-2}
    ).fit(positive.float(), reference.float())
    assert regression.coef_.dtype == ch.float32


def test_the_l1_config_is_composed_not_inherited():
    config = constrained_configs.ConstrainedRegressionConfig(
        l1={"tolerance": 1e-6, "iterations": 40}
    )
    assert config.l1.tolerance == 1e-6 and config.l1.iterations == 40
    assert not hasattr(config, "tolerance")
    assert config.iterations == 1


def test_flat_l1_spellings_are_translated_with_a_warning():
    with pytest.warns(DeprecationWarning, match="iterations, tolerance"):
        config = constrained_configs.ConstrainedRegressionConfig(
            iterations=40, tolerance=1e-6, rho=1e-2
        )
    assert config.l1.iterations == 40 and config.l1.tolerance == 1e-6
    assert config.iterations == 1 and config.rho == 1e-2


def test_the_l1_section_wins_over_a_flat_spelling_and_an_instance_is_refused():
    with pytest.warns(DeprecationWarning):
        config = constrained_configs.ConstrainedRegressionConfig(
            tolerance=1e-6, l1={"tolerance": 1e-5}
        )
    assert config.l1.tolerance == 1e-5
    with pytest.raises(ValueError, match="inside l1"):
        constrained_configs.ConstrainedRegressionConfig(tolerance=1e-6, l1=config.l1)


def test_the_config_without_flat_spellings_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        constrained_configs.ConstrainedRegressionConfig(rho=1e-2)


def test_each_phase_is_one_solve_and_records_the_inner_diagnostics():
    positive, reference = _basis_values(seed=0)
    regression = constrained_regression.ConstrainedRegression(
        hyperparameters={"rho": 1e-2}
    ).fit(positive, reference)
    procedure = regression.procedure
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


def test_a_failed_inner_solve_ends_the_search_unconverged_with_a_message():
    positive, reference = _basis_values(seed=0)
    regression = constrained_regression.ConstrainedRegression(
        hyperparameters={"rho": 1e-2, "l1": {"iterations": 2}}
    ).fit(positive, reference)
    procedure = regression.procedure
    assert not regression.converged_
    assert len(procedure.phases) == 1
    assert procedure.final.metrics["inner_converged"] is False
    assert "did not converge after 2 iterations" in str(procedure.phase_convergence)
    assert regression.coef_ is not None


def test_the_search_is_the_models_phase_policy():
    positive, reference = _basis_values(seed=0)
    regression = constrained_regression.ConstrainedRegression(
        hyperparameters={"rho": 1e-2}
    ).fit(positive, reference)
    assert isinstance(
        regression.trainer.phase_policy, multiplier_search.MultiplierSearch
    )

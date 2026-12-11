# Author: pstefanou12@
"""Smoke tests of the experiment pipeline on tiny grids."""

import json

import pytest
import torch as ch

from experiments import methods, metrics, runner
from experiments.configs import base, runtime, sample_complexity
from experiments.families import normal

_ONE_DIM = base.ScenarioConfig(dims=1, truncation="box")
_FAST_PSGD = base.psgd(iterations=200)


def _fit(method: base.MethodConfig, scenario: base.ScenarioConfig, n: int):
    family = normal.Normal()
    built = family.scenario(scenario)
    sample = family.draw(built, n, ch.Generator().manual_seed(0))
    fit = methods.build(method).fit(
        family, built, sample, ch.Generator().manual_seed(0)
    )
    return family, built, fit


@pytest.mark.parametrize("truncation", normal.TRUNCATIONS)
def test_scenarios_have_the_requested_mass(truncation):
    family = normal.Normal()
    scenario = family.scenario(
        base.ScenarioConfig(dims=3, truncation=truncation, alpha=0.2)
    )
    sample = family.draw(scenario, 20000, ch.Generator().manual_seed(0))
    assert abs(sample.alpha - 0.2) < 0.01


def test_box_scenario_reports_its_box():
    family = normal.Normal()
    lower, upper = family.scenario(base.ScenarioConfig(dims=2, truncation="box")).box()
    assert lower[1] == -float("inf") and upper.isinf().all()
    half_space = family.scenario(base.ScenarioConfig(dims=2))
    assert half_space.box() is None


def test_newton_matches_the_exact_mle_and_naive_does_not():
    family, scenario, exact = _fit(base.EXACT_MLE, _ONE_DIM, 5000)
    truth = family.parameters(scenario.truth)
    _, _, newton = _fit(base.NEWTON, _ONE_DIM, 5000)
    _, _, naive = _fit(base.NAIVE, _ONE_DIM, 5000)
    exact_kl = metrics.score(family, truth, exact.parameters, None)["kl"]
    newton_scores = metrics.score(family, truth, newton.parameters, exact.parameters)
    naive_kl = metrics.score(family, truth, naive.parameters, None)["kl"]
    # Newton fits delphi's training split, 80% of the sample, so it sits
    # within the statistical error of the exact MLE rather than on it.
    assert newton_scores["kl_to_reference"] < exact_kl
    assert newton_scores["kl"] < 2 * exact_kl
    assert naive_kl > 10 * exact_kl


def test_scipy_agrees_with_the_exact_mle():
    pytest.importorskip("scipy")
    _, _, exact = _fit(base.EXACT_MLE, _ONE_DIM, 2000)
    _, _, fit = _fit(base.SCIPY, _ONE_DIM, 2000)
    for name, value in exact.parameters.items():
        assert ch.allclose(fit.parameters[name], value, atol=1e-4)


def test_r_agrees_with_the_exact_mle_on_a_box():
    box = base.ScenarioConfig(dims=2, truncation="box")
    _, _, fit = _fit(base.R_TMVTNORM, box, 1000)
    if fit.status.startswith(methods.R_UNAVAILABLE):
        pytest.skip(fit.status)
    _, _, exact = _fit(base.EXACT_MLE, box, 1000)
    for name, value in exact.parameters.items():
        assert ch.allclose(fit.parameters[name], value, atol=1e-2)


def test_inapplicable_methods_say_why():
    half_space = base.ScenarioConfig(dims=2)
    assert _fit(base.SCIPY, half_space, 100)[2].status.startswith("skipped")
    assert _fit(base.R_TMVTNORM, half_space, 100)[2].status.startswith("skipped")


def test_runner_resumes_and_scores_against_the_reference(tmp_path):
    experiment = base.ExperimentConfig(
        name="tiny",
        grids=[base.GridConfig(scenarios=[_ONE_DIM], sample_sizes=[200])],
        seeds=[0],
        methods=[base.NAIVE, _FAST_PSGD, base.EXACT_MLE],
    )
    table = runner.run_experiment(experiment, workers=2, results=tmp_path)
    assert len(table) == 3
    assert (table["status"] == "ok").all()  # pylint: disable=unsubscriptable-object
    psgd = table.set_index("method").loc[_FAST_PSGD.name]
    assert psgd["kl_to_reference"] >= 0.0
    metadata = json.loads((tmp_path / "tiny" / "metadata.json").read_text())
    assert metadata["git_sha"]
    # A rerun finds every fit done and runs nothing.
    rows = (tmp_path / "tiny" / "rows.jsonl").read_text()
    runner.run_experiment(experiment, workers=2, results=tmp_path)
    assert (tmp_path / "tiny" / "rows.jsonl").read_text() == rows


@pytest.mark.parametrize("module", [sample_complexity, runtime])
def test_configs_build_and_expand(module):
    for smoke in (True, False):
        experiment = module.config(smoke=smoke)
        tasks = runner.expand(experiment)
        assert len({task.key for task in tasks}) == len(tasks)

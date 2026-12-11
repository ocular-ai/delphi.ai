# Author: pstefanou12@
"""Experiment 1: error against sample size, for every method.

The 1-d normal on an interval, and the d-dim normal on a box and on a
random half-space, each of survival mass 0.3; n on a log grid from 1e2 to
1e5, 20 seeds.

Usage::

    just experiment sample_complexity --smoke
"""

from experiments.configs import base

SAMPLE_SIZES = [100, 316, 1000, 3162, 10000, 31623, 100000]
DIMS = [2, 5, 10, 20]


def config(smoke: bool = False) -> base.ExperimentConfig:
    """Return the experiment, or a tiny grid of it when smoke."""
    one_dim = base.ScenarioConfig(dims=1, truncation="box")
    if smoke:
        return base.ExperimentConfig(
            name="sample_complexity_smoke",
            grids=[
                base.GridConfig(
                    scenarios=[one_dim, base.ScenarioConfig(dims=2, truncation="box")],
                    sample_sizes=[200, 2000],
                )
            ],
            seeds=[0],
            methods=base.standard_methods([base.psgd(iterations=500)]),
        )
    scenarios = [one_dim]
    for dims in DIMS:
        scenarios.append(base.ScenarioConfig(dims=dims, truncation="box"))
        scenarios.append(base.ScenarioConfig(dims=dims, truncation="half_space"))
    return base.ExperimentConfig(
        name="sample_complexity",
        grids=[base.GridConfig(scenarios=scenarios, sample_sizes=SAMPLE_SIZES)],
        seeds=list(range(20)),
        methods=base.standard_methods(),
    )

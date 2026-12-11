# Author: pstefanou12@
"""Experiment 2: wall time against sample size and against dimension.

Time against n on the 2-d box, and against d at n = 10^4, both of survival
mass 0.3, 5 seeds. The time each method takes to come within 10% of the
exact MLE's error is read off the same rows.

Usage::

    just experiment runtime --smoke
"""

from experiments.configs import base

SAMPLE_SIZES = [100, 1000, 10000, 100000]
DIMS = [1, 2, 5, 10, 20]


def config(smoke: bool = False) -> base.ExperimentConfig:
    """Return the experiment, or a tiny grid of it when smoke."""
    if smoke:
        return base.ExperimentConfig(
            name="runtime_smoke",
            grids=[
                base.GridConfig(
                    scenarios=[base.ScenarioConfig(dims=2, truncation="box")],
                    sample_sizes=[200, 1000],
                ),
                base.GridConfig(
                    scenarios=[base.ScenarioConfig(dims=3, truncation="box")],
                    sample_sizes=[500],
                ),
            ],
            seeds=[0],
            methods=base.standard_methods([base.psgd(iterations=500)]),
        )
    return base.ExperimentConfig(
        name="runtime",
        grids=[
            base.GridConfig(
                scenarios=[base.ScenarioConfig(dims=2, truncation="box")],
                sample_sizes=SAMPLE_SIZES,
            ),
            base.GridConfig(
                scenarios=[
                    base.ScenarioConfig(dims=dims, truncation="box") for dims in DIMS
                ],
                sample_sizes=[10000],
            ),
        ],
        seeds=list(range(5)),
        methods=base.standard_methods(),
    )

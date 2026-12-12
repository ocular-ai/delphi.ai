# Author: pstefanou12@
"""Configs shared by every experiment: scenarios, methods and grids.

An experiment runs every method on every grid point: each grid's scenarios
times its sample sizes, times the seeds.

Usage::

    from experiments.configs import base

    experiment = base.ExperimentConfig(
        name="demo",
        grids=[
            base.GridConfig(
                scenarios=[base.ScenarioConfig(dims=1, truncation="half_space")],
                sample_sizes=[100, 1000],
            )
        ],
        seeds=[0, 1],
        methods=base.standard_methods(),
    )
"""

from collections.abc import Sequence
from typing import Any, Literal

import pydantic

MethodKind = Literal["naive", "delphi", "scipy", "r_tmvtnorm", "exact_mle"]
Estimate = Literal["avg", "ema", "final", "best"]


class ScenarioConfig(pydantic.BaseModel):
    """A target distribution and the set that truncates it.

    Attributes:
        family: Name of the family in the runner's registry.
        dims: Dimension of the target.
        truncation: Name of a truncation set the family defines.
        alpha: Survival mass of the set under the target.
        set_seed: Seed of the set's random shape, fixed across the seeds of
            the grid, so every seed samples the same problem.
    """

    model_config = pydantic.ConfigDict(frozen=True)

    family: str = "normal"
    dims: int = pydantic.Field(default=1, ge=1)
    truncation: str = "half_space"
    alpha: float = pydantic.Field(default=0.3, gt=0.0, lt=1.0)
    set_seed: int = 0

    @property
    def label(self) -> str:
        """Return a name unique within an experiment, for rows and files."""
        return f"{self.family}-d{self.dims}-{self.truncation}-a{self.alpha:g}"


class MethodConfig(pydantic.BaseModel):
    """One estimator and its settings.

    Attributes:
        name: Label in the results, unique within an experiment.
        kind: Which implementation in ``experiments.methods`` runs it.
        hyperparameters: Passed to delphi's estimator, for ``"delphi"``.
        estimate: The iterate delphi reports: the average for SGD-type
            optimizers, the final iterate for Newton.
    """

    model_config = pydantic.ConfigDict(frozen=True)

    name: str
    kind: MethodKind
    hyperparameters: dict[str, Any] = pydantic.Field(default_factory=dict)
    estimate: Estimate = "avg"


class GridConfig(pydantic.BaseModel):
    """Scenarios crossed with sample sizes."""

    scenarios: list[ScenarioConfig]
    sample_sizes: list[pydantic.PositiveInt]


class ExperimentConfig(pydantic.BaseModel):
    """A full experiment.

    Attributes:
        name: Directory name under ``experiments/results``.
        grids: The grid points, each run for every seed and method.
        seeds: Seeds of the draws; each (scenario, n, seed) is one sample
            that every method fits.
        methods: The estimators compared.
    """

    name: str
    grids: list[GridConfig]
    seeds: list[int]
    methods: list[MethodConfig]

    @pydantic.model_validator(mode="after")
    def check_unique_names(self) -> "ExperimentConfig":
        """Require distinct method names, which key the results."""
        names = [method.name for method in self.methods]
        if len(set(names)) != len(names):
            raise ValueError(f"method names must be unique; got {names}.")
        return self


def psgd(
    lr: float = 1e-2,
    batch_size: int = 10,
    scheduler: str = "fisher",
    iterations: int = 2500,
) -> MethodConfig:
    """Return delphi's projected SGD at the given settings."""
    return MethodConfig(
        name=f"psgd_lr{lr:g}_b{batch_size}_{scheduler}",
        kind="delphi",
        hyperparameters={
            "optimizer": "sgd",
            "lr": lr,
            "batch_size": batch_size,
            "scheduler": scheduler,
            "iterations": iterations,
        },
    )


def adam(lr: float = 1e-2, batch_size: int = 10, iterations: int = 2500):
    """Return delphi's procedure with Adam in place of SGD."""
    return MethodConfig(
        name=f"adam_lr{lr:g}_b{batch_size}",
        kind="delphi",
        hyperparameters={
            "optimizer": "adam",
            "lr": lr,
            "batch_size": batch_size,
            "iterations": iterations,
        },
    )


NAIVE = MethodConfig(name="naive", kind="naive")
NEWTON = MethodConfig(
    name="newton",
    kind="delphi",
    hyperparameters={"optimizer": "newton"},
    estimate="final",
)
SCIPY = MethodConfig(name="scipy", kind="scipy")
R_TMVTNORM = MethodConfig(name="r_tmvtnorm", kind="r_tmvtnorm")
EXACT_MLE = MethodConfig(name="exact_mle", kind="exact_mle")


def standard_methods(
    psgd_methods: Sequence[MethodConfig] = (),
) -> list[MethodConfig]:
    """Return every method, with delphi's PSGD at its defaults if none given."""
    return [
        NAIVE,
        *(psgd_methods or (psgd(),)),
        NEWTON,
        adam(),
        SCIPY,
        R_TMVTNORM,
        EXACT_MLE,
    ]

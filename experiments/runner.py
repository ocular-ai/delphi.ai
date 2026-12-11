# Author: pstefanou12@
"""Run an experiment's grid and write tidy results.

Every (scenario, n, seed, method) is one fit in its own process, on one
thread, so fits neither share state nor compete for cores within a process.
Each (scenario, n, seed) is one sample, drawn identically for every method
and excluded from the timing. The exact MLE runs first, so every other fit
is also scored against it.

Results go to ``experiments/results/<name>/``: ``rows.jsonl``, appended as
fits finish, which makes a rerun resume where the last one stopped;
``results.csv``, the same rows as a table; ``config.json``; and
``metadata.json``, the git SHA and the machine.

Usage::

    just experiment sample_complexity --smoke
    python -m experiments.runner runtime --workers 8
"""

import argparse
from collections.abc import Iterable, Mapping, Sequence
import concurrent.futures
import dataclasses
import datetime
import importlib
import itertools
import json
import multiprocessing
import os
import pathlib
import platform
import subprocess
import sys
from typing import Any, Optional
import zlib

import pandas as pd
import torch as ch

from delphi.base import errors
from experiments import methods, metrics
from experiments.configs import base
from experiments.families import base as family_base
from experiments.families import normal

FAMILIES: dict[str, type] = {"normal": normal.Normal}
REPOSITORY = pathlib.Path(__file__).resolve().parents[1]
RESULTS = REPOSITORY / "experiments" / "results"
# The errors a fit may raise without the grid stopping: a singular matrix or
# a divergent optimizer fails that fit alone.
_FIT_ERRORS = (RuntimeError, ValueError, ArithmeticError)


@dataclasses.dataclass(frozen=True)
class Task:
    """One fit of the grid.

    Attributes:
        experiment: The experiment's name.
        scenario: The scenario config.
        method: The method config.
        num_samples: Size of the truncated sample.
        seed: Seed of the draw and of the fit.
        reference: The exact MLE's parameters as lists, if computed.
    """

    experiment: str
    scenario: base.ScenarioConfig
    method: base.MethodConfig
    num_samples: int
    seed: int
    reference: Optional[dict[str, list]] = None

    @property
    def sample_key(self) -> str:
        """Return the key of the sample, shared by every method."""
        return f"{self.scenario.label}|n{self.num_samples}|s{self.seed}"

    @property
    def key(self) -> str:
        """Return the key of the fit, unique within the experiment."""
        return f"{self.sample_key}|{self.method.name}"


def expand(experiment: base.ExperimentConfig) -> list[Task]:
    """Return every fit of the experiment's grid, once where grids overlap."""
    tasks: dict[str, Task] = {}
    for grid in experiment.grids:
        points = itertools.product(
            grid.scenarios, grid.sample_sizes, experiment.seeds, experiment.methods
        )
        for scenario, num_samples, seed, method in points:
            task = Task(experiment.name, scenario, method, num_samples, seed)
            tasks.setdefault(task.key, task)
    return list(tasks.values())


def _to_lists(parameters: family_base.Parameters) -> dict[str, list]:
    return {name: value.tolist() for name, value in parameters.items()}


def _to_tensors(parameters: Mapping[str, list]) -> family_base.Parameters:
    return {
        name: ch.tensor(value, dtype=ch.float64) for name, value in parameters.items()
    }


def run(task: Task) -> dict[str, Any]:
    """Draw the task's sample, fit it, and return its row."""
    ch.set_num_threads(1)
    family = FAMILIES[task.scenario.family]()
    scenario = family.scenario(task.scenario)
    # A seed from the sample's key, so every method fits the same draw.
    data_seed = zlib.crc32(task.sample_key.encode())
    sample = family.draw(
        scenario, task.num_samples, ch.Generator().manual_seed(data_seed)
    )
    reference = None if task.reference is None else _to_tensors(task.reference)
    try:
        fit = methods.build(task.method).fit(
            family, scenario, sample, ch.Generator().manual_seed(task.seed)
        )
        scores = metrics.score(
            family, family.parameters(scenario.truth), fit.parameters, reference
        )
    except _FIT_ERRORS as e:
        fit, scores = methods.skipped(f"failed: {type(e).__name__}: {e}"), {}
    return {
        "key": task.key,
        "experiment": task.experiment,
        "scenario": task.scenario.label,
        "family": task.scenario.family,
        "dims": task.scenario.dims,
        "truncation": task.scenario.truncation,
        "alpha": task.scenario.alpha,
        "empirical_alpha": sample.alpha,
        "n": task.num_samples,
        "seed": task.seed,
        "method": task.method.name,
        "kind": task.method.kind,
        "status": fit.status,
        "seconds": fit.seconds,
        "iterations": fit.iterations,
        "stop_reason": fit.stop_reason,
        **scores,
        "parameters": None if fit.parameters is None else _to_lists(fit.parameters),
    }


def _git_sha() -> str:
    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=REPOSITORY,
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip()

    sha = git("rev-parse", "HEAD") or "unknown"
    return f"{sha}-dirty" if git("status", "--porcelain") else sha


def metadata() -> dict[str, Any]:
    """Return the git SHA and the machine, which the results depend on."""
    return {
        "git_sha": _git_sha(),
        "started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": sys.version,
        "torch": ch.__version__,
        "torch_threads_per_fit": 1,
    }


def _completed(rows_path: pathlib.Path) -> dict[str, dict[str, Any]]:
    if not rows_path.exists():
        return {}
    with rows_path.open() as f:
        rows = (json.loads(line) for line in f if line.strip())
        return {row["key"]: row for row in rows}


def _prepare(directory: pathlib.Path, experiment: base.ExperimentConfig) -> None:
    """Create the results directory, refusing one written by another config."""
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.json"
    config = experiment.model_dump(mode="json")
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise errors.InvalidArgumentValueError(
            f"{directory} holds results of a different config; delete it to start over."
        )
    config_path.write_text(json.dumps(config, indent=2))
    (directory / "metadata.json").write_text(json.dumps(metadata(), indent=2))


def _run_all(
    tasks: Sequence[Task], workers: int, rows_path: pathlib.Path
) -> Iterable[dict[str, Any]]:
    """Run tasks one process each, appending and yielding rows as they finish."""
    if not tasks:
        return
    context = multiprocessing.get_context("spawn")
    with (
        concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=context, max_tasks_per_child=1
        ) as pool,
        rows_path.open("a") as f,
    ):
        futures = [pool.submit(run, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{row['key']}: {row['status']} in {row['seconds']:.3f}s")
            yield row


def run_experiment(
    experiment: base.ExperimentConfig,
    workers: int,
    results: pathlib.Path = RESULTS,
) -> pd.DataFrame:
    """Run every fit not yet in the results and return the full table.

    Args:
        experiment: The experiment.
        workers: Fits run at once, one process each.
        results: Directory holding one subdirectory per experiment.

    Returns:
        One row per fit, also written to ``results.csv``.
    """
    directory = results / experiment.name
    _prepare(directory, experiment)
    rows_path = directory / "rows.jsonl"
    done = _completed(rows_path)
    tasks = [task for task in expand(experiment) if task.key not in done]
    first = [task for task in tasks if task.method.kind == "exact_mle"]
    for row in _run_all(first, workers, rows_path):
        done[row["key"]] = row
    references = {
        row["key"].rsplit("|", 1)[0]: row["parameters"]
        for row in done.values()
        if row["kind"] == "exact_mle" and row["parameters"] is not None
    }
    rest = [
        dataclasses.replace(task, reference=references.get(task.sample_key))
        for task in tasks
        if task.method.kind != "exact_mle"
    ]
    for row in _run_all(rest, workers, rows_path):
        done[row["key"]] = row
    table = pd.DataFrame(done.values()).drop(columns=["parameters"])
    table.to_csv(directory / "results.csv", index=False)
    return table


def load_config(name: str, smoke: bool) -> base.ExperimentConfig:
    """Return the config ``experiments.configs.<name>`` defines."""
    module = importlib.import_module(f"experiments.configs.{name}")
    return module.config(smoke=smoke)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Run the experiment named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("name", help="a module of experiments.configs")
    parser.add_argument("--smoke", action="store_true", help="run the tiny grid")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) // 2),
        help="fits run at once, one process each",
    )
    args = parser.parse_args(argv)
    table = run_experiment(load_config(args.name, args.smoke), args.workers)
    summary = table.groupby(["scenario", "n", "method"])[["kl", "seconds"]].median()
    print(summary.to_string())


if __name__ == "__main__":
    main()

# Author: pstefanou12@
"""Time the test suite from pytest's JUnit XML reports.

The tests already fit every estimator, so their durations are the
benchmark. ``summarize`` reduces one or more JUnit XML files, such as one
per CI shard, to per-test and per-module seconds and the environment they
ran in; ``compare`` sets two summaries side by side.

Usage::

    just benchmark delphi/stats     # run, summarize, print the slowest
    just benchmark-compare old.json # compare with a saved results.json

    python -m tools.benchmark summarize a.xml b.xml --out results.json
    python -m tools.benchmark table results.json
    python -m tools.benchmark compare old.json new.json
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import contextlib
from importlib import metadata
import json
import os
import pathlib
import platform
from typing import Any, Optional
from xml.etree import ElementTree

import fire

from delphi.base import errors

OUT = pathlib.Path("build") / "benchmark" / "results.json"
# A module this many times slower than before is flagged.
SLOWDOWN = 2.0
# Modules faster than this are too short to time reliably on a shared runner.
MIN_SECONDS = 1.0


def _module(classname: str) -> str:
    """Return the test module of a JUnit classname, which may name a class."""
    parts = classname.split(".")
    for i, part in enumerate(parts):
        if part.endswith("_test"):
            return ".".join(parts[: i + 1])
    return classname


def _cases(path: pathlib.Path) -> Iterator[tuple[str, str, float]]:
    """Yield (test id, module, seconds) for each test that ran in a report."""
    try:
        root = ElementTree.parse(path).getroot()
    except (OSError, ElementTree.ParseError) as e:
        raise errors.ProfilingError(f"Cannot read {path}: {e}") from e
    for case in root.iter("testcase"):
        if case.find("skipped") is not None:
            continue
        classname = case.get("classname", "")
        yield (
            f"{classname}::{case.get('name')}",
            _module(classname),
            float(case.get("time", 0.0)),
        )


def _environment() -> dict[str, Any]:
    """Describe the machine and packages the tests ran on."""
    environment: dict[str, Any] = {
        "python": platform.python_version(),
        "machine": platform.platform(),
        "cpus": os.cpu_count(),
    }
    with contextlib.suppress(metadata.PackageNotFoundError):
        environment["torch"] = metadata.version("torch")
    if "GITHUB_SHA" in os.environ:
        environment["commit"] = os.environ["GITHUB_SHA"]
    return environment


def summarize(*reports: str, out: str = str(OUT)) -> None:
    """Write per-test and per-module durations from JUnit XML reports.

    Args:
        *reports: Paths of pytest ``--junitxml`` files.
        out: Path of the JSON summary to write.

    Raises:
        ProfilingError: If no report is given, one cannot be read, or none
            holds a test that ran.
    """
    if not reports:
        raise errors.ProfilingError("Give at least one JUnit XML report.")
    tests: dict[str, float] = {}
    modules: dict[str, float] = {}
    for report in reports:
        for test, module, seconds in _cases(pathlib.Path(report)):
            tests[test] = tests.get(test, 0.0) + seconds
            modules[module] = modules.get(module, 0.0) + seconds
    if not tests:
        raise errors.ProfilingError(f"No test ran in {', '.join(reports)}.")
    results = {
        "environment": _environment(),
        "seconds": round(sum(tests.values()), 3),
        "modules": {k: round(v, 3) for k, v in sorted(modules.items())},
        "tests": {k: round(v, 3) for k, v in sorted(tests.items())},
    }
    path = pathlib.Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")


def _load(path: str) -> Mapping[str, Any]:
    try:
        return json.loads(pathlib.Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise errors.ProfilingError(f"Cannot read {path}: {e}") from e


def _slowest(durations: Mapping[str, float], limit: int) -> list[str]:
    ranked = sorted(durations.items(), key=lambda item: -item[1])[:limit]
    return [f"| `{name}` | {seconds:.2f} |" for name, seconds in ranked]


def table(results: str, limit: int = 10) -> str:
    """Return a markdown table of the slowest modules and tests.

    Args:
        results: Path of a JSON summary written by ``summarize``.
        limit: How many modules and tests to list.
    """
    summary = _load(results)
    environment = summary["environment"]
    machine = ", ".join(f"{k} {v}" for k, v in environment.items())
    lines = [
        f"{len(summary['tests'])} tests in {summary['seconds']:.1f} s "
        f"of test time ({machine}).",
        "",
        "| Slowest modules | Seconds |",
        "|---|---:|",
        *_slowest(summary["modules"], limit),
        "",
        "| Slowest tests | Seconds |",
        "|---|---:|",
        *_slowest(summary["tests"], limit),
    ]
    return "\n".join(lines)


def _ratio(old: Optional[float], new: Optional[float]) -> Optional[float]:
    if old is None or new is None:
        return None
    return new / max(old, 1e-3)


def compare(old: str, new: str, slowdown: float = SLOWDOWN) -> str:
    """Return a markdown comparison of two summaries, module by module.

    Modules over ``slowdown`` times slower and taking at least
    ``MIN_SECONDS`` are flagged; added and removed tests are listed.

    Args:
        old: Path of the earlier JSON summary.
        new: Path of the later JSON summary.
        slowdown: The ratio of new to old seconds that flags a module.
    """
    before, after = _load(old), _load(new)
    old_modules, new_modules = before["modules"], after["modules"]
    rows = []
    for module in sorted(old_modules.keys() | new_modules.keys()):
        old_seconds = old_modules.get(module)
        new_seconds = new_modules.get(module)
        ratio = _ratio(old_seconds, new_seconds)
        if ratio is None:
            flag = "removed" if new_seconds is None else "new"
        elif ratio > slowdown and new_modules[module] >= MIN_SECONDS:
            flag = "**SLOWER**"
        else:
            flag = ""
        rows.append((ratio, module, old_seconds, new_seconds, flag))
    rows.sort(key=lambda row: -(row[0] or 0.0))

    def cell(seconds: Optional[float]) -> str:
        return "" if seconds is None else f"{seconds:.2f}"

    total = _ratio(before["seconds"], after["seconds"])
    lines = [
        f"Test time {before['seconds']:.1f} s -> {after['seconds']:.1f} s "
        f"({total:.2f}x).",
        "",
        "| Module | Old s | New s | Ratio | |",
        "|---|---:|---:|---:|---|",
    ]
    for ratio, module, old_seconds, new_seconds, flag in rows:
        shown = "" if ratio is None else f"{ratio:.2f}"
        lines.append(
            f"| `{module}` | {cell(old_seconds)} | {cell(new_seconds)} "
            f"| {shown} | {flag} |"
        )
    added = sorted(after["tests"].keys() - before["tests"].keys())
    removed = sorted(before["tests"].keys() - after["tests"].keys())
    for title, names in (("New tests", added), ("Removed tests", removed)):
        if names:
            lines += ["", f"{title} ({len(names)}):", ""]
            lines += [f"- `{name}`" for name in names]
    return "\n".join(lines)


if __name__ == "__main__":
    fire.Fire({"summarize": summarize, "table": table, "compare": compare})

# Author: pstefanou12@
"""Time one fixed fit of every delphi estimator.

An estimator is a public, concrete ``DelphiModel`` subclass with a config,
found by walking ``delphi`` as ``tools.export_api`` does; each needs a case
in ``tools.benchmark_cases``, and the run fails on one without. Each fit
records its wall time, the trainer's steps and the time per step to
``build/benchmark/results.json``, and a markdown table goes to stdout.

Usage::

    just benchmark                         # every estimator
    just benchmark --only TruncatedBeta,Lasso
    just benchmark --profile               # and a flame graph of each fit
    just benchmark --compare old.json      # flag fits over 2x slower

``--profile`` reruns each case in a child process under py-spy, writing
``build/benchmark/profiles/<name>.svg``; with ``--profile-format
speedscope`` it writes ``<name>.speedscope.json`` instead and adds each
fit's heaviest frames to the results.
"""

from __future__ import annotations

import argparse
import collections
from collections.abc import Iterable, Mapping, Sequence
import inspect
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional

import pydantic
import torch as ch

from delphi.delphi import DelphiModel
from tools import benchmark_cases, export_api

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "benchmark"
# A fit this many times slower than the previous run's is flagged.
SLOWDOWN = 2.0
# Frames on at least this share of a fit's samples are its call spine, the
# same for every fit, and say nothing about where its time goes.
_SPINE = 0.9
# Cumulative time is reported for delphi's own frames, less the trainer's
# loop, which every fit runs through.
_OWN = "delphi/"
_LOOP = "delphi/trainer.py"
_FORMATS = {
    "svg": ("flamegraph", ".svg"),
    "speedscope": ("speedscope", ".speedscope.json"),
}


def discover() -> list[type]:
    """Return every estimator class, sorted by name."""
    found = {}
    for module in export_api.modules():
        for name, value in vars(module).items():
            if (
                inspect.isclass(value)
                and value.__module__ == module.__name__
                and issubclass(value, DelphiModel)
                and not name.startswith("_")
                and not inspect.isabstract(value)
                and _has_config(value)
                and name not in benchmark_cases.BASES
            ):
                found[name] = value
    return [found[name] for name in sorted(found)]


def _has_config(cls: type) -> bool:
    config = getattr(cls, "defaults", None)
    return inspect.isclass(config) and issubclass(config, pydantic.BaseModel)


def missing_cases(names: Iterable[str]) -> tuple[list[str], list[str]]:
    """Return the estimators without a case, and the cases without one."""
    names = set(names)
    return (
        sorted(names - set(benchmark_cases.CASES)),
        sorted(set(benchmark_cases.CASES) - names),
    )


def _timed_fit(model: Any, args: Sequence[Any]) -> float:
    """Fit the model and return the wall time; profiles are cut to this frame."""
    start = time.perf_counter()
    model.fit(*args)
    return time.perf_counter() - start


def _steps(model: Any) -> Optional[int]:
    """Return the trainer steps a fit took, refinement included, if known."""
    procedure = getattr(model, "procedure", None)
    if procedure is None:
        return None
    refinement = getattr(model, "refinement", None)
    return procedure.iterations + (refinement.iterations if refinement else 0)


def run_case(name: str, seed: int = 0) -> dict[str, Any]:
    """Build and fit one case.

    Args:
        name: The estimator's class name, a key of ``CASES``.
        seed: Seeds the data and the fit alike.

    Returns:
        The fit's seconds, steps and seconds per step.
    """
    ch.manual_seed(seed)
    model, args = benchmark_cases.CASES[name].build()
    ch.manual_seed(seed)
    seconds = _timed_fit(model, args)
    steps = _steps(model)
    return {
        "seconds": seconds,
        "steps": steps,
        "seconds_per_step": seconds / steps if steps else None,
    }


def profile_case(name: str, profile_format: str, threads: int) -> dict[str, Any]:
    """Run one case in a child process under py-spy.

    Args:
        name: The estimator's class name.
        profile_format: ``svg`` or ``speedscope``.
        threads: Torch threads in the child.

    Returns:
        The child's record of the fit, with the profile's path, and its
        heaviest frames for a speedscope profile.

    Raises:
        RuntimeError: If py-spy or the child fails.
    """
    py_spy = shutil.which("py-spy") or str(
        pathlib.Path(sys.executable).parent / "py-spy"
    )
    py_spy_format, suffix = _FORMATS[profile_format]
    profile = OUT / "profiles" / f"{name}{suffix}"
    profile.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        record = pathlib.Path(scratch) / "results.json"
        command = [
            py_spy, "record", "--format", py_spy_format, "-o", str(profile),
            "--", sys.executable, "-m", "tools.benchmark", "--only", name,
            "--threads", str(threads), "--out", str(record), "--quiet",
        ]  # fmt: skip
        child = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, check=False
        )
        if child.returncode != 0 or not record.exists():
            raise RuntimeError(f"profiling {name} failed:\n{child.stderr[-2000:]}")
        result = json.loads(record.read_text())["estimators"][name]
    result["profile"] = str(profile.relative_to(ROOT))
    if profile_format == "speedscope":
        result["frames"] = hot_frames(profile)
    return result


def _frame_key(frame: Mapping[str, Any]) -> str:
    path = frame.get("file") or ""
    for marker in ("site-packages/", f"{ROOT}/"):
        if marker in path:
            path = path.split(marker, 1)[1]
    return f"{frame['name']} ({path})"


def hot_frames(
    path: pathlib.Path, top: int = 3, within: Optional[str] = "_timed_fit"
) -> dict[str, list[list[Any]]]:
    """Return a speedscope profile's heaviest frames.

    Self time is a frame's share of samples it is the innermost Python
    frame of, native calls it makes included; cumulative time its share of
    samples it appears in, for delphi's frames less the trainer and the
    call spine every fit shares.

    Args:
        path: A py-spy speedscope profile.
        top: Frames to return of each kind.
        within: Count only samples under a frame of this name, by default
            the timed fit; None counts every sample.

    Returns:
        ``self`` and ``cumulative``, each a list of [frame, share] pairs.
    """
    data = json.loads(path.read_text())
    frames = data["shared"]["frames"]
    keys = [_frame_key(frame) for frame in frames]
    fit = {i for i, frame in enumerate(frames) if frame["name"] == within}
    own: collections.Counter[str] = collections.Counter()
    total: collections.Counter[str] = collections.Counter()
    weight = 0.0
    for profile in data["profiles"]:
        for stack, sample_weight in zip(
            profile["samples"], profile["weights"], strict=True
        ):
            if not stack or (within is not None and not fit.intersection(stack)):
                continue
            weight += sample_weight
            own[keys[stack[-1]]] += sample_weight
            for key in {keys[i] for i in stack}:
                total[key] += sample_weight
    if not weight:
        return {"self": [], "cumulative": []}
    below_spine = [
        (key, value)
        for key, value in total.most_common()
        if value < _SPINE * weight and f"({_OWN}" in key and f"({_LOOP})" not in key
    ]
    return {
        "self": [
            [key, round(value / weight, 3)] for key, value in own.most_common(top)
        ],
        "cumulative": [
            [key, round(value / weight, 3)] for key, value in below_spine[:top]
        ],
    }


def compare(
    new: Mapping[str, Mapping[str, Any]], old: Mapping[str, Mapping[str, Any]]
) -> dict[str, Optional[float]]:
    """Return each estimator's time over its time in an earlier run.

    Args:
        new: This run's estimators.
        old: An earlier run's estimators.

    Returns:
        The ratio per estimator of new, None where old lacks it.
    """
    ratios: dict[str, Optional[float]] = {}
    for name, result in new.items():
        before = old.get(name, {}).get("seconds")
        ratios[name] = result["seconds"] / before if before else None
    return ratios


def table(
    results: Mapping[str, Mapping[str, Any]],
    ratios: Optional[Mapping[str, Optional[float]]] = None,
) -> str:
    """Return the results as a markdown table, slowest first."""
    header = ["estimator", "seconds", "steps", "ms/step"]
    if ratios is not None:
        header.append("vs previous")
    if any("frames" in result for result in results.values()):
        header.append("top self frames")
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, result in sorted(results.items(), key=lambda item: -item[1]["seconds"]):
        per_step = result["seconds_per_step"]
        row = [
            name,
            f"{result['seconds']:.2f}",
            str(result["steps"] if result["steps"] is not None else "-"),
            f"{1000 * per_step:.2f}" if per_step else "-",
        ]
        if ratios is not None:
            row.append(_ratio_cell(ratios.get(name)))
        if "top self frames" in header:
            row.append(
                "<br>".join(
                    f"{share:.0%} {frame}"
                    for frame, share in result.get("frames", {}).get("self", [])
                )
            )
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _ratio_cell(ratio: Optional[float]) -> str:
    if ratio is None:
        return "new"
    flag = " **SLOWER**" if ratio > SLOWDOWN else ""
    return f"{ratio:.2f}x{flag}"


def _metadata(threads: int) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {
        "commit": commit or None,
        "python": platform.python_version(),
        "torch": ch.__version__,
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
        "threads": threads,
    }


def _parse(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--only", help="Comma-separated estimator class names.")
    parser.add_argument(
        "--profile", action="store_true", help="Profile each fit with py-spy."
    )
    parser.add_argument("--profile-format", choices=sorted(_FORMATS), default="svg")
    parser.add_argument("--compare", type=pathlib.Path, help="An earlier results.json.")
    parser.add_argument("--out", type=pathlib.Path, default=OUT / "results.json")
    # One thread keeps runs comparable across machines and with each other.
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--quiet", action="store_true", help="Print no table.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Run the benchmark."""
    args = _parse(argv)
    ch.set_num_threads(args.threads)
    names = [cls.__name__ for cls in discover()]
    missing, stale = missing_cases(names)
    if missing or stale:
        sys.exit(
            f"estimators without a case in tools/benchmark_cases.py: {missing}; "
            f"cases naming no estimator: {stale}"
        )
    if args.only:
        selected = args.only.split(",")
        unknown = sorted(set(selected) - set(names))
        if unknown:
            sys.exit(f"no estimator named {unknown}")
        names = selected
    # Read before the run, which may overwrite the same file.
    previous = None
    if args.compare is not None and args.compare.exists():
        previous = json.loads(args.compare.read_text())["estimators"]
    results = {}
    for name in names:
        if args.profile:
            results[name] = profile_case(name, args.profile_format, args.threads)
        else:
            results[name] = run_case(name)
        if not args.quiet:
            print(f"{name}: {results[name]['seconds']:.2f}s", file=sys.stderr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {"metadata": _metadata(args.threads), "estimators": results}, indent=1
        )
        + "\n"
    )
    ratios = None if previous is None else compare(results, previous)
    if not args.quiet:
        print(table(results, ratios))
        print(f"\ntotal fit time: {sum(r['seconds'] for r in results.values()):.1f}s")


if __name__ == "__main__":
    main()

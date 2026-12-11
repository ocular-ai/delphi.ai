# Author: pstefanou12@
"""Write a py-spy flame graph of each test module.

Each ``*_test.py`` under the given paths runs serially under py-spy, which
follows one process, and its flame graph goes to
``build/profile/tests/<module path with dots>.svg``.

Usage::

    just profile-tests delphi/stats --jobs 4
    python -m tools.profile_tests delphi/base --speedscope
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent import futures
import pathlib
import shutil
import subprocess
import sys

import fire

from delphi.base import errors

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "profile" / "tests"
# More would contend with each other for cores and skew the profiles.
MAX_JOBS = 4


def find_test_modules(paths: Iterable[str]) -> list[pathlib.Path]:
    """Return the test modules at or under the given paths, sorted.

    Raises:
        ProfilingError: If a path does not exist.
    """
    found: set[pathlib.Path] = set()
    for name in paths:
        path = pathlib.Path(name).resolve()
        if path.is_file() and path.name.endswith("_test.py"):
            found.add(path)
        elif path.is_dir():
            found.update(path.rglob("*_test.py"))
        else:
            raise errors.ProfilingError(f"No test module or directory {name}.")
    return sorted(found)


def output_path(module: pathlib.Path, out: pathlib.Path, ext: str) -> pathlib.Path:
    """Name a module's flame graph by its dotted path from the repository."""
    if module.is_relative_to(ROOT):
        module = module.relative_to(ROOT)
    return out / f"{'.'.join(module.with_suffix('').parts)}.{ext}"


def _record(
    py_spy: str, module: pathlib.Path, target: pathlib.Path, marker: str
) -> str:
    """Profile one module, returning an error message or the empty string."""
    fmt = "speedscope" if target.suffix == ".json" else "flamegraph"
    pytest = [sys.executable, "-m", "pytest", "-n", "0", "-p", "no:testmon"]
    command = [py_spy, "record", "--format", fmt, "-o", str(target), "--"]
    command += [*pytest, "-q", "-m", marker, str(module)]
    run = subprocess.run(command, capture_output=True, text=True, check=False)
    if target.exists():
        return ""
    return f"{module}: {run.stderr.strip()[-500:]}"


def profile_tests(
    *paths: str,
    jobs: int = 1,
    marker: str = "not slow",
    speedscope: bool = False,
    out: str = str(OUT),
) -> None:
    """Write a flame graph of each test module under the given paths.

    Args:
        *paths: Test modules or directories to search; ``delphi`` if none.
        jobs: Modules profiled at once, at most ``MAX_JOBS``.
        marker: The pytest ``-m`` expression selecting the tests to run.
        speedscope: Write ``.speedscope.json`` files for speedscope.app
            instead of SVG flame graphs.
        out: Directory of the flame graphs.

    Raises:
        ProfilingError: If py-spy is missing, ``jobs`` is out of range, a
            path does not exist, or a module's flame graph was not written.
    """
    if not 1 <= jobs <= MAX_JOBS:
        raise errors.ProfilingError(f"jobs must be 1 to {MAX_JOBS}: {jobs}.")
    py_spy = shutil.which("py-spy")
    if py_spy is None:
        raise errors.ProfilingError(
            "py-spy is not installed; run `poetry run pip install py-spy`."
        )
    modules = find_test_modules(paths or ("delphi",))
    directory = pathlib.Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    ext = "speedscope.json" if speedscope else "svg"
    targets = [output_path(module, directory, ext) for module in modules]
    for target in targets:
        target.unlink(missing_ok=True)
    with futures.ThreadPoolExecutor(jobs) as pool:
        runs = pool.map(
            _record,
            [py_spy] * len(modules),
            modules,
            targets,
            [marker] * len(modules),
        )
        failures = [failure for failure in runs if failure]
    print(f"Wrote {len(modules) - len(failures)} flame graphs to {directory}.")
    if failures:
        missing = "\n".join(failures)
        raise errors.ProfilingError(f"No flame graph for:\n{missing}")


if __name__ == "__main__":
    fire.Fire(profile_tests)

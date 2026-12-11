# Author: pstefanou12@
# Task runner for delphi.ai.
#
# Every recipe goes through poetry so the environment is identical locally,
# in pre-commit, and in CI. Do not invoke ruff/pylint/mypy/pytest directly.

set shell := ["bash", "-euo", "pipefail", "-c"]
# Forward recipe arguments through "$@" so a quoted one survives, which
# {{ARGS}} does not: it splits on whitespace and turns -m "not slow" into two.
set positional-arguments

# List the available recipes.
default:
    @just --list

# Install the project together with its dev dependencies.
install:
    poetry install --with dev

# Install py-spy for the profile recipes; it is not in the lock file yet.
install-profiler:
    poetry run pip install py-spy

# Print the package version from pyproject.toml.
version:
    @poetry version --short

# Re-resolve dependencies and rewrite poetry.lock.
lock:
    poetry lock

# Sync the environment to poetry.lock exactly, removing stale packages.
sync:
    poetry sync --with dev

# Format the codebase in place.
fmt:
    poetry run ruff format delphi/

# Check formatting without modifying files, of the given paths or delphi/.
fmt-check *PATHS:
    poetry run ruff format --check "${@:-delphi/}"

# Lint and apply safe fixes.
lint:
    poetry run ruff check --fix delphi/

# Lint the given paths or delphi/ without modifying files. ch.Tensor(...)
# is the legacy constructor: it ignores the data's dtype, takes no dtype
# argument, and ch.Tensor(3) is an uninitialized length-3 tensor. Build
# tensors with ch.tensor(...); ch.Tensor stays for annotations and
# isinstance, which the grep skips.
lint-check *PATHS:
    poetry run ruff check "${@:-delphi/}"
    ! grep -rnE --include='*.py' '\b(ch|torch)\.Tensor\(' "${@:-delphi/}"

# Detect logical errors with pylint, in the given paths or delphi/.
pylint *PATHS:
    poetry run pylint --errors-only "${@:-delphi/}"

# Type-check the given paths or delphi/ with mypy.
typecheck *PATHS:
    poetry run mypy "${@:-delphi/}"

# Run the tests affected by local changes, one per core. pytest-testmon
# records the code each test executes and reruns only tests whose code changed
# since the last run; the first run runs the whole suite. CI runs without
# testmon unless CI_TESTMON is set, as the PR tier sets it.
# `--testmon-noselect` forces a full local run, `-m "not slow"` skips the fits
# over a minute, `-m "not slow and not long"` runs only what a PR runs, and
# `-n 0` runs serially, which `-s` needs. Extra arguments are forwarded to
# pytest.
test *ARGS:
    # Python 3.14's default sys.monitoring core credits a line only to the
    # first test that runs it, so testmon would miss most dependencies.
    if [ -n "${CI:-}" ] && [ -z "${CI_TESTMON:-}" ]; then poetry run pytest -n auto --dist worksteal "$@"; else COVERAGE_CORE=ctrace poetry run pytest --testmon -n auto --dist worksteal "$@"; fi

# Record each test's duration in .test_durations, by which CI splits the
# suite into balanced groups. Rerun when tests are added or slowed. Four
# workers match a CI runner's cores; more would time the tests contending
# for cores and inflate the slow ones.
durations:
    poetry run pytest -p no:testmon -n 4 -m "not slow" --store-durations

# Writes build/profile/<name>.svg, a flame graph; extra arguments go to the
# target. A target with :: or ending _test.py runs under pytest, serially,
# since py-spy follows one process.
# Profile a pytest node or a script with py-spy.
profile TARGET *ARGS:
    just _py-spy flamegraph svg "$@"

# Profile as `profile` does, into a .speedscope.json for speedscope.app.
profile-speedscope TARGET *ARGS:
    just _py-spy speedscope speedscope.json "$@"

# Writes build/profile/tests/<module path with dots>.svg. Takes --jobs N
# (at most 4) to profile modules at once, --marker EXPR (default "not
# slow"), and --speedscope for .speedscope.json files.
# Profile each test module under the given paths, or delphi/, with py-spy.
profile-tests *ARGS:
    poetry run python -m tools.profile_tests "$@"

_py-spy FORMAT EXT TARGET *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    format="$1" ext="$2" target="$3"; shift 3
    name="$(printf '%s' "$target" | sed -E 's|^.*/||; s|\.py||; s|[^A-Za-z0-9]+|_|g; s|_+$||')"
    mkdir -p build/profile
    if [[ "$target" == *::* || "$target" == *_test.py ]]; then
        run=(python -m pytest -p no:testmon -n 0 -q "$target" "$@")
    else
        run=(python "$target" "$@")
    fi
    poetry run py-spy record --format "$format" -o "build/profile/$name.$ext" -- "${run[@]}"

# Prints the slowest modules and tests; save build/benchmark/results.json
# to compare a later run with it. Extra arguments go to pytest, after the
# default -m "not slow".
# Time the test suite as CI runs it, into build/benchmark/results.json.
benchmark *ARGS:
    #!/usr/bin/env bash
    set -uo pipefail
    mkdir -p build/benchmark
    rm -f build/benchmark/junit.xml
    poetry run pytest -p no:testmon -n auto --dist worksteal -m "not slow" \
        --junitxml=build/benchmark/junit.xml "$@"
    status=$?
    if [ -f build/benchmark/junit.xml ]; then
        poetry run python -m tools.benchmark summarize build/benchmark/junit.xml \
            --out build/benchmark/results.json &&
        poetry run python -m tools.benchmark table build/benchmark/results.json
    fi
    exit "$status"

# Summarize JUnit XML reports into build/benchmark/results.json.
benchmark-summarize +REPORTS:
    mkdir -p build/benchmark
    poetry run python -m tools.benchmark summarize "$@" --out build/benchmark/results.json

# Print build/benchmark/results.json as a Markdown table.
benchmark-table:
    poetry run python -m tools.benchmark table build/benchmark/results.json

# Compare the latest `just benchmark` results with a saved results.json.
benchmark-compare OLD:
    poetry run python -m tools.benchmark compare "$1" build/benchmark/results.json

# Branch coverage of delphi/. Extra arguments are forwarded to pytest.
cov *ARGS:
    poetry run pytest --cov=delphi --cov-branch \
        --cov-report=term-missing "$@"

# Install the pre-push git hooks.
hooks:
    poetry run pre-commit install --hook-type pre-push

# Static gate: exactly what pre-commit runs on push. Does not run the suite.
check: fmt-check lint-check pylint typecheck

# Full gate: the static checks plus the test suite.
ci: check test

# Build the sdist and wheel into dist/, checking that they ship py.typed
# and no tests.
build:
    rm -rf dist
    poetry build
    unzip -l dist/*.whl | grep -q 'delphi/py.typed'
    ! unzip -l dist/*.whl | grep -qE '/tests/|_test\.py'

# Write the docs site's API manifest and its JSON Schema to build/api/. It
# fails on a public class it cannot document.
docs-api:
    poetry run python tools/export_api.py --out build/api/api.json --schema build/api/api.schema.json

# Write the papers in delphi/base/papers.py into CITATION.cff's references.
citation:
    poetry run python tools/citation.py

# The current branch must be pushed first.
# Upload the current branch's build to TestPyPI.
release-test:
    gh workflow run release.yml --ref "$(git branch --show-current)" -f environment=release-test
    @echo "Follow it with: gh run watch"

# Pushing the tag runs the Release workflow. Refuses a dirty tree, a branch
# other than master, or a master that differs from origin's.
# Tag master's head with pyproject.toml's version and release it to PyPI.
release:
    #!/usr/bin/env bash
    set -euo pipefail
    version="$(poetry version --short)"
    [ "$(git branch --show-current)" = master ] || { echo "release from master"; exit 1; }
    [ -z "$(git status --porcelain)" ] || { echo "commit or drop your changes first"; exit 1; }
    git fetch -q origin master
    [ "$(git rev-parse HEAD)" = "$(git rev-parse origin/master)" ] || { echo "master differs from origin/master"; exit 1; }
    git tag -a "v$version" -m "delphi $version"
    git push origin "v$version"
    echo "Pushed v$version; follow it with: gh run watch"

# Remove tool caches.
clean:
    rm -rf .mypy_cache .pytest_cache .ruff_cache
    find . -type d -name __pycache__ -prune -exec rm -rf {} +

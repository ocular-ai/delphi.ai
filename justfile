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

# Re-resolve dependencies and rewrite poetry.lock.
lock:
    poetry lock

# Sync the environment to poetry.lock exactly, removing stale packages.
sync:
    poetry sync --with dev

# Format the given paths, or delphi/ and experiments/, in place.
fmt *PATHS:
    [ $# -gt 0 ] || set -- delphi/ experiments/; poetry run ruff format "$@"

# Check the formatting of the given paths, or delphi/ and experiments/.
fmt-check *PATHS:
    [ $# -gt 0 ] || set -- delphi/ experiments/; poetry run ruff format --check "$@"

# Lint the given paths, or delphi/ and experiments/, applying safe fixes.
lint *PATHS:
    [ $# -gt 0 ] || set -- delphi/ experiments/; poetry run ruff check --fix "$@"

# Lint the given paths, or delphi/ and experiments/, without modifying
# them. ch.Tensor(...)
# is the legacy constructor: it ignores the data's dtype, takes no dtype
# argument, and ch.Tensor(3) is an uninitialized length-3 tensor. Build
# tensors with ch.tensor(...); ch.Tensor stays for annotations and
# isinstance, which the grep skips.
lint-check *PATHS:
    [ $# -gt 0 ] || set -- delphi/ experiments/; poetry run ruff check "$@"
    [ $# -gt 0 ] || set -- delphi/ experiments/; ! grep -rnE --include='*.py' '\b(ch|torch)\.Tensor\(' "$@"

# Run pylint's error checks on the given paths, or delphi/ and experiments/.
pylint *PATHS:
    [ $# -gt 0 ] || set -- delphi/ experiments/; poetry run pylint --errors-only "$@"

# Type-check the given paths, or delphi/ and experiments/, with mypy.
typecheck *PATHS:
    [ $# -gt 0 ] || set -- delphi/ experiments/; poetry run mypy "$@"

# Run the tests affected by local changes, one per core. pytest-testmon
# records the code each test executes and reruns only tests whose code changed
# since the last run; the first run, and every run in CI, runs the whole suite.
# `--testmon-noselect` forces a full local run, `-m "not slow"` skips the fits
# over a minute, `-m "not slow and not long"` runs only what a PR runs, and
# `-n 0` runs serially, which `-s` needs. Extra arguments are forwarded to
# pytest.
test *ARGS:
    # Python 3.14's default sys.monitoring core credits a line only to the
    # first test that runs it, so testmon would miss most dependencies.
    if [ -n "${CI:-}" ]; then poetry run pytest -n auto --dist worksteal "$@"; else COVERAGE_CORE=ctrace poetry run pytest --testmon -n auto --dist worksteal "$@"; fi

# Record each test's duration in .test_durations, by which CI splits the
# suite into balanced groups. Rerun when tests are added or slowed. Four
# workers match a CI runner's cores; more would time the tests contending
# for cores and inflate the slow ones.
durations:
    poetry run pytest -p no:testmon -n 4 -m "not slow" --store-durations

# Branch coverage of delphi/. Extra arguments are forwarded to pytest.
cov *ARGS:
    poetry run pytest --cov=delphi --cov-branch \
        --cov-report=term-missing "$@"

# tmvtnorm goes to the user's R library; without R, the R baseline skips.
# Install the dev and experiments dependencies, and R's tmvtnorm.
install-experiments:
    poetry install --with dev,experiments
    if command -v Rscript >/dev/null; then Rscript -e 'if (!requireNamespace("tmvtnorm", quietly = TRUE)) { lib <- Sys.getenv("R_LIBS_USER"); dir.create(lib, recursive = TRUE, showWarnings = FALSE); install.packages("tmvtnorm", lib = lib, repos = "https://cloud.r-project.org") }'; else echo "R not found: the R baseline will be skipped"; fi

# --smoke runs its tiny grid; --workers N sets the fits run at once.
# Run experiments/configs/<NAME>.py into experiments/results/.
experiment NAME *ARGS:
    poetry run python -m experiments.runner "$@"

# Install the pre-push git hooks.
hooks:
    poetry run pre-commit install --hook-type pre-push

# Static gate: exactly what pre-commit runs on push. Does not run the suite.
check: fmt-check lint-check pylint typecheck

# Full gate: the static checks plus the test suite.
ci: check test

# Each must ship py.typed, and no tests, experiments or notebooks.
# Build the sdist and wheel into dist/.
build:
    rm -rf dist
    poetry build
    unzip -l dist/*.whl | grep -q 'delphi/py.typed'
    ! unzip -l dist/*.whl | grep -qE '/tests/|_test\.py|experiments/|notebooks/'
    ! tar -tzf dist/*.tar.gz | grep -qE '/(experiments|notebooks)/'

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

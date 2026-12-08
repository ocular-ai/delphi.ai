# Contributing to delphi

Thanks for helping. This page covers how to set up, the code style, what a
pull request needs, and how releases go out. [AGENTS.md](AGENTS.md) holds
the full conventions, with examples; they apply to people and coding
agents alike.

## Setting up

You need Python 3.10 to 3.14, [Poetry](https://python-poetry.org) and
[`just`](https://github.com/casey/just). The README's
[Install](README.md#install) section has one-line installers, and an asdf
route if you would rather pin Python with `.python-version`.

```bash
git clone https://github.com/ocular-ai/delphi.ai.git
cd delphi.ai
just install    # poetry install --with dev
just hooks      # pre-push hooks that run the static checks
```

Run everything through `just` or `poetry run`, so your environment matches
CI's.

## Style and standards

delphi follows the
[Google Python Style Guide](https://google.github.io/styleguide/pyguide.html),
and [AGENTS.md](AGENTS.md) is the full rulebook, with examples. `just lint`
and `just fmt` (ruff) enforce the formatting and import order, and pylint
(`--errors-only`) and mypy check the files you change; the rest is up to
you and review. The points that come up most:

- **Files** start with an author line, `# Author: <github-handle>@`, then a
  module docstring.
- **Lines** are at most 80 characters, joined inside parentheses rather
  than with backslashes.
- **Imports** name modules, not the names in them: `import delphi.trainer`
  then `delphi.trainer.Trainer`, and
  `from delphi.utils import helpers` then `helpers.vech`. Never import
  relatively. Package `__init__.py` files import nothing.
- **Docstrings** are Google style (`Args:`, `Returns:`, `Raises:`) on
  every public module, class and function, with a one-line summary under
  80 characters. Usage examples go in the module docstring.
- **Comments** say why, not what, in a line or two of full sentences.
- **Names** are `lower_with_under` for modules, functions and variables,
  `CapWords` for classes, and `UPPER_WITH_UNDER` for constants. A module
  is named after the class it defines.
- **Types** annotate every public signature, with `Optional[X]` rather
  than `X | None` and `collections.abc` types (`Sequence`, `Mapping`) for
  arguments.
- **Tensors** are built with `ch.tensor(...)`, never `ch.Tensor(...)`.
- **Errors** raise a class from `delphi.base.errors`, never a bare
  builtin, with a message saying what was wrong; add a subclass there when
  none fits. Tools raise theirs from `tools/errors.py`. `assert` is only
  for tests.
- **Tests** sit beside their module in `tests/`, named `<module>_test.py`.
- **Scripts** live in `tools/`, read their arguments with
  [Google Fire](https://github.com/google/python-fire) rather than
  argparse, and get a `just` recipe.
- **Hyperparameters** live in pydantic configs under `delphi/configs`, one
  module per model, not in constructor arguments.

## Making a change

1. Branch from `master`. Keep a pull request to one concern; a change that
   builds on another open PR can branch from it and target it (a stacked
   PR), and moves to `master` once that PR merges.
2. Read the nearby code, configs and tests first, and follow the model
   interfaces already there: hyperparameters live in pydantic configs under
   `delphi/configs`, and training runs through `delphi.trainer.Trainer`.
3. Add or update tests with any change in behavior. Tests sit beside their
   module in `tests/`, named `<module>_test.py`.
4. Check what you touched:

   ```bash
   just lint
   just fmt
   poetry run pylint --errors-only <changed files>
   poetry run mypy <changed files>
   just test <changed test files> -m "not slow"
   ```

   Run the whole suite (`just test --testmon-noselect`) when you change
   code most of the package depends on: `delphi/delphi.py`,
   `delphi/trainer.py`, `delphi/configs/base.py`, a base model or
   distribution class, or a shared test helper.

5. Push and open a pull request against `master`. Describe what changed
   and why, and how you checked it.

### Test tiers

Fits are slow, so tests carry markers:

- `slow`: a fit over a minute. CI never runs these; run the ones your
  change touches yourself.
- `long`: a fit of ten seconds to a minute. Skipped on a pull request, run
  by the merge queue.

A pull request runs the static checks and `-m "not slow and not long"`,
narrowed by pytest-testmon to the tests reaching code it changed, as
recorded by master's last run; a PR that changes anything but Python
sources (configs, the lock file, workflows, data files) or a `conftest.py`
runs the whole tier. The merge queue runs everything but `slow`, split
across four shards.

### Reviews and merging

Reply to each review comment, and resolve its thread once it's addressed.
Add commits rather than rewriting history: never force-push a branch under
review. Pull requests merge with a merge commit through the merge queue.

## Adding a model

The README's [Architecture](README.md#architecture) section explains the
trainer and the model hooks, and
[Adding a distribution](README.md#adding-a-distribution) walks through a new
truncated family end to end. A new model needs a config in `delphi/configs`,
the model in its package, tests that it recovers known parameters, and a
README entry.

## Profiling and timing

The test suites fit every estimator, so they are both the profile targets
and the benchmark; there is no separate set of benchmark fits.

[py-spy](https://github.com/benfred/py-spy) samples a run without changing
it. It is not in the lock file yet, so install it into the environment with
`poetry run pip install py-spy`.

```bash
just profile delphi/stats/truncated/tests/truncated_linear_regression_test.py::test_1d_small_mass
just profile some_script.py --its-args
just profile-speedscope <same target>
just profile-tests delphi/stats --jobs 4
```

`just profile` writes `build/profile/<name>.svg`, a flame graph: each box
is a function, its width the share of time spent in it and its callees,
stacked on its caller. Open it in a browser and click a box to zoom in.
`just profile-speedscope` writes `<name>.speedscope.json` instead; drop it
on [speedscope.app](https://www.speedscope.app) and pick **Left Heavy**,
which merges identical stacks so the widest boxes are where the time goes.
`just profile-tests [paths]` writes one flame graph per test module under
the paths (default `delphi/`) to
`build/profile/tests/<module path with dots>.svg`; `--jobs` profiles up to
four modules at once, and `--speedscope` writes speedscope files.

`just benchmark [pytest args]` runs the suite as CI does (`-m "not slow"`,
no testmon), writes pytest's JUnit report and a summary of per-test and
per-module seconds to `build/benchmark/results.json`, and prints the
slowest modules and tests. Copy `results.json` somewhere before a change,
and `just benchmark-compare <saved.json>` afterwards compares module by
module, flagging any over twice as slow and listing added and removed tests.
`build/` is gitignored, so results stay local.

In CI, the merge queue and each push to master time the full suite across
its shards: the **timings** job of the Tests workflow writes the slowest
modules and a comparison with master's last run to its job summary, and
uploads `results.json` as the `test-timings` artifact. It only reports; a
slowdown never fails the run.

## Documentation

The [docs site](https://ocular-ai.github.io/pstefanou12.github.io/delphi/) is built from an API manifest
delphi exports itself: `just docs-api` writes `build/api/api.json` and its
JSON Schema from the code's docstrings, signatures and configs. CI runs it
on every pull request and fails if a public class can't be documented, and
each release attaches both files to its GitHub release, where the site reads
the version it pins. A class is documented when its module is named after
it, so keep to that convention for anything public.

## Releasing

delphi is published to PyPI as `delphi-ai` by the **Release** workflow,
driven by two `just` recipes. You need the [GitHub CLI](https://cli.github.com)
signed in for `release-test`.

1. Set the new version by hand in `pyproject.toml`, `CITATION.cff` and the
   README's BibTeX, and merge that change to `master`.

2. Optionally, try the build on TestPyPI first, from any pushed branch:

   ```bash
   just release-test
   pip install -i https://test.pypi.org/simple/ delphi-ai
   ```

   An index rejects a version it already has, so raise the version to retry.

3. Release from an up-to-date, clean `master`:

   ```bash
   just release
   ```

   This tags the head `v<version>` and pushes the tag. The workflow checks
   the tag matches `pyproject.toml`, builds the sdist and wheel, and
   uploads them to PyPI. `gh run watch` follows it.

## Reporting a problem

Open an issue with what you ran, what you expected, and what happened,
including the delphi version (`python -c "import delphi;
print(delphi.__version__)"`) and the torch version.

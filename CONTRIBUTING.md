# Contributing to delphi

Thanks for helping. This page covers how to set up, what a pull request
needs, and how releases go out. The coding conventions (style, imports,
docstrings, naming) are in [AGENTS.md](AGENTS.md); they apply to people
and coding agents alike.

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

A pull request runs the static checks and `-m "not slow and not long"`. The
merge queue runs everything but `slow`, split across four shards.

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

## Releasing

delphi is published to PyPI as `delphi-ai`.

1. Bump `version` in `pyproject.toml` (and in `CITATION.cff` and the README's
   BibTeX) in a pull request, and merge it.
2. Optionally, run the **Release** workflow by hand from the Actions tab: it
   builds from `master` and uploads to TestPyPI, so you can check
   `pip install -i https://test.pypi.org/simple/ delphi-ai`. TestPyPI
   rejects a version it already has, so this works once per version.
3. Publish a GitHub release tagged with the version (`v0.3.0` or `0.3.0`).
   The Release workflow checks the tag matches `pyproject.toml`, builds the
   sdist and wheel, and uploads them to PyPI.

## Reporting a problem

Open an issue with what you ran, what you expected, and what happened,
including the delphi version (`python -c "import delphi;
print(delphi.__version__)"`) and the torch version.

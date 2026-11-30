# Project instructions

Delphi is a Python package for statistics and machine learning. Keep shared
interfaces general; truncation is one supported area, not the package's scope.

## Style

Follow the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)
and the project conventions in `CLAUDE.md`.

- Write concise code, documentation, and explanations. Avoid needless abstraction.
- Keep comments succinct: explain a non-obvious reason or constraint, usually
  in one line. Omit comments that repeat names, types, syntax, or docstrings.
- Use Google-style docstrings for public modules, classes, and functions.
  Document caller needs: arguments, results, shapes, and relevant exceptions.
- Use four spaces, an 80-character line limit, implicit line continuation,
  and trailing commas in multiline sequences.
- Use `snake_case` for modules and functions, `CapWords` for classes, and
  `UPPER_SNAKE_CASE` for constants. Choose descriptive names.
- Annotate public signatures. Use `Optional` and `Union`; prefer abstract
  collection types from `collections.abc`. Do not annotate `self`, `cls`,
  or the return type of `__init__`.
- Use specific exceptions for validation, not assertions. Avoid mutable
  defaults and mutable global state. Keep functions focused.
- Preserve author comments; new Python files use `# Author: githubhandle@`
  with the actual author's handle.

## Imports

- Use absolute imports. Group standard library, third-party, and `delphi`
  imports separately; sort each group by module name.
- Keep package `__init__.py` files empty: no re-exports or `__all__`.
- Import config, model, stats, and utility modules rather than their members.
  Alias config modules as `<module>_configs` only to resolve name conflicts.
- Import top-level modules as `import delphi.trainer`, for example, and
  reference members through that path. Direct imports for base classes are OK.
- Import torch submodules rather than individual members. Use `ch.tensor(...)`
  or `torch.tensor(...)` to construct tensors, not `Tensor(...)`.
- Guard annotation-only imports with `TYPE_CHECKING` when appropriate.

## Development

- Read nearby code, configs, and tests before editing. Follow existing model
  interfaces and hooks; keep training orchestration in the trainer.
- Use Poetry and just. Install dependencies with `just install`; run tools
  through `just` or `poetry run`.
- Keep changes focused. Add or update tests when behavior changes.
- Tests live alongside modules in `tests/`, named `<module>_test.py`.
- Run `just lint` and `just fmt`; review any unrelated changes they produce.
  Run pylint and mypy on changed Python files, not the whole package:

  ```bash
  poetry run pylint --errors-only <changed files>
  poetry run mypy <changed files>
  just test <changed test files> -m "not slow"
  ```

- Run slow fits when the change affects them. Testmon selects affected tests.
- Run the full suite for changes to `delphi/delphi.py`, `delphi/trainer.py`,
  `delphi/configs/base.py`, base model/distribution classes, or shared test
  helpers. Use `just test --testmon-noselect` to force all tests locally.
- Avoid `just check` for routine local changes: it checks the whole package.
  CI runs the complete checks.

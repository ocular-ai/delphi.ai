# AGENTS.md

Delphi is a Python package for statistics and machine learning. Keep shared
interfaces general; truncation is one supported area, not the package's scope.

This file defines coding conventions for delphi.ai. All code must follow the
[Google Python Style Guide](https://google.github.io/styleguide/pyguide.html).

## Development

- Install dependencies with `just install`, and run every tool through a
  `just` recipe (`just --list`), never `poetry run` or the tool itself.
- Read nearby code, configs, and tests before editing. Follow existing model
  interfaces and hooks; keep training orchestration in the trainer.
- Keep changes focused. Add or update tests when behavior changes.
- Write concise code, documentation, and explanations. Avoid needless
  abstraction.
- Tests live alongside modules in `tests/`, named `<module>_test.py`.

## Development order

Follow the test-first process of MIT's
[6.031](https://web.mit.edu/6.031/www/sp22/): spec, test, implement. The
tests exist and run before any implementation is written. Once the
requirements and expected behavior are clear, use this order for each change.
Exploratory work and timing spikes may start in a scratch directory outside
the repo and are never committed; the code that lands still follows this
order.

1. **Specify the interface first.** Define the modules, classes, typed
   function and method signatures, and docstrings before writing
   implementation logic. Document inputs, outputs, state changes, errors, and
   the constraints callers must meet. Leave new bodies as stubs.
   For existing code, update the contract without removing working behavior.
2. **Write tests against that contract, then run them.** Design them as
   described in [Test design](#test-design). For a bug fix, reproduce the
   defect with a focused regression test. A bug fix or a change to existing
   behavior must fail for the expected reason, not an import error or an
   unimplemented stub; a behavior-preserving refactor must pass.
   For new code, check that each test fails against a deliberately wrong
   result.
3. **Implement the behavior.** Fill in the stubs or change the existing
   implementation, then rerun the tests from step 2.
4. **Run the affected suites.** Use the targeted checks below. Investigate
   failures, correct the implementation or an incorrect expectation, and
   rerun the relevant tests. Time a change aimed at speed under a protocol
   fixed before measuring: the same command and machine load, at least two
   runs per side, the median, and the threshold that counts as a change.
   Report the checks run and any remaining gaps.

## Test design

A failing test should point to the one component that broke. Aim for the
fewest, simplest tests that give confidence in each part of the software.

- **Test one component at a time.** Use the smallest input that exercises it,
  and do not go through the components that use it. Test a parser on a short
  string with a known result, not by running the program that calls it.
- **Give each test a purpose.** It covers a distinct behavior or catches a
  plausible failure. Do not write a separate test for every small variation:
  choose one representative input per kind of behavior, and use a short
  parameter table when several cases share the same check.
- **Test each behavior once, in the suite of the module that owns it.** Other
  suites rely on it: a component's tests do not recheck its dependencies.
- **Cover general behavior and edge cases.** Include the boundaries, invalid
  inputs, and failure modes the spec names, such as an empty input or the
  largest allowed value.
- **Test the spec, not the implementation.** Derive expected values
  independently of the code, for example by hand, and check public
  behavior rather than private helpers or call order.
- **Limit side effects.** Tests do not depend on each other or on order. Seed
  randomness, write only to temporary directories, and restore any
  global state. Prefer a small real input to a mock.
- **Keep integration tests few and separate.** They check only what unit
  tests cannot: that components work together and produce the right result
  end to end. Keep them in their own files, apart from the unit tests.

## Linting and testing

The pre-push hooks check the pushed files; CI runs every check and the whole
suite. Locally, check only what the change touches:

- Run `just fmt`, then `just lint` and `just check` on the changed files,
  and review any unrelated changes they produce. `just check` with no
  paths covers the whole package; leave that to CI.
- Run the tests of the changed modules, skipping the slow fits unless the
  change is to one. Testmon then reruns only tests whose code changed.
- Run the full suite (`just test` with no paths) only when the change
  reaches code that many directories depend on: `delphi/delphi.py`,
  `delphi/trainer.py`, `delphi/configs/base.py`, a base model or
  distribution class, or a shared test helper. Use
  `just test --testmon-noselect` to force all tests locally.

```bash
just fmt
just lint <changed files>
just check <changed files>
just test <changed test files> -m "not slow"
```

## Imports

Follow the [Google style guide's import rules](https://google.github.io/styleguide/pyguide.html#22-imports).

- Import packages and modules only, never classes, functions or constants.
  Only `typing`, `collections.abc` and `typing_extensions` are exempt.
- Use `import x` for a top-level package or module, and `from x import y`
  for a module `y` in package `x`.
- Use `from x import y as z` only when `y` clashes with another name in the
  file, or when `y` is inconveniently long. Use `import y as z` only for a
  standard abbreviation such as `import torch as ch`.
- Never use relative imports; always use the full package path.
- Separate import groups with a blank line: standard library first, then
  third-party packages, then first-party (`delphi`) imports.
- Prefer abstract types from `collections.abc` (e.g. `Iterable`, `Sequence`,
  `Mapping`) over their `typing` equivalents.
- Within each import group, sort alphabetically by module name (mixing
  `import x` and `from x import y` styles alphabetically together).
- No blank lines within a group; one blank line between groups.
- Enforced by ruff's isort rules, so `just lint` fixes ordering for you.

```python
# correct
import os
from collections.abc import Iterable

import numpy as np
import torch as ch

from delphi.utils import helpers

# wrong
from . import helpers
from delphi.utils.helpers import vech
from typing import Iterable
```

### delphi-specific import rules

- **Package `__init__.py` files import nothing**: no re-exports, no
  `__all__`. Import a class or function from the module that defines it.

- **`delphi.configs`**: import the submodule that defines the config. Alias
  it as `<module>_configs` only when its name clashes with another name in
  the file.

  ```python
  # correct
  from delphi.configs.stats.truncated import regression
  regression.TruncatedRegressionConfig(**hyperparameters)

  # wrong
  from delphi import configs
  configs.TruncatedRegressionConfig(**hyperparameters)
  from delphi.configs.stats.truncated.regression import TruncatedRegressionConfig
  ```

- **Models** (`delphi.stats.*`, `delphi.distributions.truncated.*`): import
  the module that defines the model.

  ```python
  # correct
  from delphi.stats.truncated import truncated_linear_regression
  truncated_linear_regression.TruncatedLinearRegression(phi, alpha)

  # wrong
  from delphi import stats
  stats.TruncatedLinearRegression(phi, alpha)
  ```

- **`delphi.utils.*` submodules** (`constants`, `datasets`, `helpers`):
  import the module, not names from it.

  ```python
  # correct
  from delphi.utils import datasets, helpers
  helpers.vech(...)
  datasets.make_train_and_val(...)

  # wrong
  from delphi.utils.helpers import unvech, vech
  ```

- **`delphi.stats.*` submodules** (e.g. `losses`): import the module.

  ```python
  # correct
  from delphi.stats import losses
  losses.TruncatedProbitMLE.apply(...)

  # wrong
  from delphi.stats.losses import TruncatedProbitMLE
  ```

- **Top-level `delphi` modules** (e.g. `trainer`, `training`): use
  `from delphi import X` and reference as `X.Y`. When a local variable would
  shadow `X`, rename the variable rather than alias the module.

  ```python
  # correct
  from delphi import trainer
  trainer.Trainer(...)

  # wrong
  import delphi.trainer
  from delphi.trainer import Trainer
  ```

- **torch submodules**: import the submodule from its package.
  `just check` rejects `import torch.x`.

  ```python
  # correct
  from torch import distributions, nn
  from torch.utils import data

  # wrong
  import torch.distributions
  from torch.nn import Softmax
  ```

- **Tensors**: construct them with `ch.tensor(...)` or `torch.tensor(...)`,
  not `Tensor(...)`.

- **Base classes and errors** follow the same rule: import the module and
  write `class Foo(delphi.DelphiModel)` or `raise errors.EstimationError`.


## Naming

| Type | Style | Example |
|------|-------|---------|
| Packages/modules | `lower_with_under` | `truncated_normal` |
| Classes | `CapWords` | `TruncatedNormal` |
| Functions/methods | `lower_with_under` | `fit_model` |
| Constants | `UPPER_WITH_UNDER` | `DEFAULT_LR` |
| Internal names | `_leading_underscore` | `_compute_loss` |

- Avoid single-character names except `i`, `j`, `k` (loop counters), `e`
  (exception handlers), and `f` (file handles).
- Name a design matrix `X` and its targets `y`, in solvers and estimators
  alike, and disable pylint's `invalid-name` on that line.
- A pydantic section ends in `Config`, never `Options` or `Spec`.
- Do not embed type information in names (e.g., use `mapping` not `name_dict`).

## Docstrings

All public modules, classes, and functions must have docstrings using triple
double-quotes `"""`.

**Module docstring:**

```python
"""Short description of the module.

Longer description with usage examples if needed.
"""
```

**Function/method docstring:**

```python
def fit(self, x: ch.Tensor, y: ch.Tensor) -> None:
    """Fit the model to truncated data.

    Args:
        x: Input feature matrix of shape (n, d).
        y: Target values of shape (n,).

    Returns:
        None

    Raises:
        ValueError: If x and y have incompatible shapes.
    """
```

**Class docstring:**

```python
class TruncatedNormal:
    """Estimates parameters of a truncated normal distribution.

    Fits mean and variance using maximum likelihood under a known
    truncation set defined by a survival function phi.

    Attributes:
        loc_: Estimated mean after fitting.
        variance_: Estimated variance after fitting.
    """
```

- Keep the one-line summary under 80 characters.
- Follow the one-line summary with a blank line before the body.
- Document what a caller needs: arguments, return value, and anything
  surprising. Do not narrate the implementation — a body that needs narrating
  should be refactored instead.
- Methods that override a parent and do not change behavior do not need a
  docstring.

## Formatting

- **Line length:** 80 characters maximum.
- **Indentation:** 4 spaces; never tabs.
- Use implicit line joining inside parentheses rather than backslashes.
- Two blank lines between top-level definitions; one blank line between methods.
- Trailing commas on multi-line sequences when the closing bracket is on its own
  line.

```python
# correct — implicit join with parens
result = (
    some_long_variable_name
    + another_long_variable_name
    + yet_another_variable
)

# wrong — backslash continuation
result = some_long_variable_name \
    + another_long_variable_name
```

## Comments

- Block comments precede the code they describe, indented to the same level.
- Inline comments are separated from the statement by at least two spaces and
  start with `# `.
- Write in complete sentences with proper punctuation.
- Do not state the obvious; explain *why*, not *what*.
- Be terse: one line where possible, two at most. A comment that needs more
  is a sign the code needs a better name, or that the explanation belongs in
  the docstring.
- Name the specific cause — a method, a field, a constraint — instead of
  narrating a mechanism. Never restate language or library semantics the
  reader can look up.
- Say it once. Do not repeat in a comment what the adjacent docstring, type
  annotation, or field name already says.
- Apply this test before keeping a comment: delete it and reread the code. If
  nothing is lost, leave it deleted.
- Never label a block. `# Instance variables.`, `# Module-level constants.`,
  `# Algorithm hyperparameters.` and `# Override parent defaults.` describe
  structure that is already visible, and go stale when the block moves.
- A comment that restates the class name, the field name, the type, or what
  the syntax plainly does is worse than none: it costs a read and returns
  nothing. Give the reason, the constraint, or the consequence instead.

```python
# correct — one line, names where the attribute comes from
# Created by register_parameter in pretrain_hook, which mypy cannot see.
weight: nn.Parameter

# wrong — three lines, restates how nn.Module resolves attributes
# Created with register_parameter/register_buffer during fit,
# which mypy cannot see; declared here so attribute access is
# typed rather than resolved through nn.Module.__getattr__.
weight: nn.Parameter
```

```python
class TruncatedRegressionConfig(TruncatedRegressionFieldsConfig):
    # wrong — restates the class name and the syntax, and omits the only
    # thing worth saying: where 1500 and 50 come from.
    # Override parent defaults for truncated regression.
    iterations: Optional[int] = pydantic.Field(default=1500, ge=1)

    # correct — nothing to add, so no comment
    iterations: Optional[int] = pydantic.Field(default=1500, ge=1)
```

- TODOs: `# TODO: <reference> - <description>`
- Every file must have an author comment at the top (before the module
  docstring) identifying the GitHub handle of the primary author:

```python
# Author: githubhandle@
```

- Preserve existing author comments.

## Strings

- Use f-strings for string interpolation.
- Do not accumulate strings with `+` inside loops; build a list and
  `"".join()` at the end.
- Use `"""` for multi-line strings; use `textwrap.dedent()` when indentation
  matters.
- Keep quote style consistent within a file.

```python
# correct
message = f"Epoch {epoch}: loss={loss:.4f}"

# wrong
message = "Epoch " + str(epoch) + ": loss=" + str(loss)
```

## Type Annotations

- Annotate all public function signatures.
- Annotate instance attributes where `__init__` assigns them, private ones
  included: `self.solves: int = 0`.
- Use `Optional[X]` instead of `X | None`; use `Union[X, Y]` for other unions.
- Do not annotate `self`, `cls`, or the return type of `__init__`.
- Prefer abstract types from `collections.abc`: `Sequence` over `list`,
  `Mapping` over `dict`.
- Guard annotation-only imports with `TYPE_CHECKING`:

```python
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from delphi.models import statistical
```

## Exceptions

- Raise specific exception types; never raise bare `Exception` or `BaseException`.
- Never use a bare `except:` clause; catch specific exceptions.
- Keep `try` blocks as small as possible.
- Use `finally` for cleanup; prefer `with` statements for resource management.
- Do not use `assert` for runtime input validation (use it only in tests).

```python
# correct
try:
    value = mapping[key]
except KeyError:
    raise ValueError(f"Key {key!r} not found.") from None

# wrong
try:
    value = mapping[key]
except:
    pass
```

## Classes

- Use `@property` for simple computed attributes; use explicit `get_foo()` /
  `set_foo()` methods when the logic is non-trivial.
- Define all instance attributes in `__init__`; avoid setting attributes
  in other methods.
- Prefer composition over inheritance for code reuse.

## Functions

- Keep functions under ~40 lines; extract helpers for complex logic.
- Use keyword arguments for optional parameters with non-obvious defaults.
- Avoid mutable default arguments; use `None` and initialise inside the body.

```python
# correct
def build_loader(dataset, batch_size=64, shuffle=None):
    if shuffle is None:
        shuffle = True

# wrong
def build_loader(dataset, extras=[]):
    extras.append(dataset)
```

## Lambda Functions

- Acceptable only for simple one-liners (≤ 80 characters).
- For anything longer or more complex, use a named nested function.

## Comprehensions

- A single `for` clause with an optional filter is fine.
- Multiple `for` clauses make comprehensions hard to read; use an explicit loop
  instead.

## Randomness

- Library code draws from a `ch.Generator` the caller passes as `generator`,
  and never seeds the global state.
- Tests do the same: `ch.Generator().manual_seed(0)`. Use `ch.manual_seed`
  only for `torch.distributions` sampling, which takes no generator.

## Global State

- Avoid mutable module-level state.
- Module-level constants are encouraged; name them `UPPER_WITH_UNDER`.
- If mutable global state is unavoidable, prefix with `_` and document why.

## Main Guard

Every script that is meant to be executed directly must use:

```python
if __name__ == "__main__":
    main()
```

# Author: pstefanou12@
"""Tests for delphi.base.errors, and that delphi raises and warns through it."""

import ast
from collections.abc import Iterator
import pathlib
import warnings

import pytest

from delphi.base import errors

PACKAGE = pathlib.Path(__file__).resolve().parents[2]
# Deferred and not runnable; it keeps its own exceptions until it is ported.
EXCLUDED = PACKAGE / "adversarial"
BUILTIN_RAISES = frozenset(
    {
        "AssertionError",
        "Exception",
        "IndexError",
        "KeyError",
        "RuntimeError",
        "TypeError",
        "ValueError",
    }
)
# Warnings that are not about estimation, keyed by (module, category); a
# call with no category issues a UserWarning.
ALLOWED_WARNINGS = frozenset(
    {
        ("configs/base.py", "UserWarning"),
    }
)


def _modules() -> Iterator[tuple[str, ast.Module]]:
    for path in sorted(PACKAGE.rglob("*.py")):
        if "tests" in path.parts or path.is_relative_to(EXCLUDED):
            continue
        name = path.relative_to(PACKAGE).as_posix()
        yield name, ast.parse(path.read_text(), filename=name)


def _warning_category(call: ast.Call) -> str:
    category = call.args[1] if len(call.args) > 1 else None
    for keyword in call.keywords:
        if keyword.arg == "category":
            category = keyword.value
    if category is None:
        return "UserWarning"
    return ast.unparse(category)


def _is_warnings_warn(call: ast.Call) -> bool:
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "warn"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "warnings"
    )


def test_package_raises_only_delphi_errors():
    offenders = []
    for name, tree in _modules():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Raise) or node.exc is None:
                continue
            exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            if isinstance(exc, ast.Name) and exc.id in BUILTIN_RAISES:
                offenders.append(f"{name}:{node.lineno}: raise {exc.id}")
            # The bases are abstract: raise a subclass that says what failed.
            elif isinstance(exc, ast.Attribute) and exc.attr == "BaseError":
                offenders.append(f"{name}:{node.lineno}: raise BaseError")
    assert not offenders, "raise a delphi.base.errors class:\n" + "\n".join(offenders)


def test_package_warns_only_delphi_warnings():
    offenders = []
    for name, tree in _modules():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not _is_warnings_warn(node):
                continue
            category = _warning_category(node)
            delphi_category = category.startswith("errors.") and (
                category != "errors.BaseWarning"
            )
            if delphi_category or (name, category) in ALLOWED_WARNINGS:
                continue
            offenders.append(f"{name}:{node.lineno}: {category}")
    assert not offenders, "warn with a delphi.base.errors category:\n" + "\n".join(
        offenders
    )


@pytest.mark.parametrize(
    ("error", "builtin"),
    [
        (errors.InvalidArgumentTypeError, TypeError),
        (errors.InvalidArgumentValueError, ValueError),
        (errors.EstimationError, ValueError),
        (errors.SamplingBudgetExceeded, ValueError),
        (errors.NotFittedError, RuntimeError),
    ],
)
def test_error_is_a_delphi_error_and_its_builtin(error, builtin):
    with pytest.raises(errors.BaseError):
        raise error("message")
    with pytest.raises(builtin):
        raise error("message")


def test_sampling_budget_exceeded_is_an_estimation_error():
    assert issubclass(errors.SamplingBudgetExceeded, errors.EstimationError)


@pytest.mark.parametrize(
    "warning", [errors.ConvergenceWarning, errors.EstimationWarning]
)
def test_warning_is_a_delphi_warning_and_a_user_warning(warning):
    with pytest.warns(errors.BaseWarning):
        warnings.warn("message", warning, stacklevel=1)
    assert issubclass(warning, UserWarning)

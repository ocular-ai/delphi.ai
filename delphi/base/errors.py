# Author: pstefanou12@
"""Exceptions and warnings shared across delphi.

Catch ``BaseError`` for anything delphi raises. Each subclass also
subclasses the builtin exception callers would otherwise expect, so
``except ValueError`` keeps working.
"""


class BaseError(Exception):
    """Base class for every exception delphi raises.

    Abstract: raise a subclass. ``abc`` cannot stop an exception class from
    being raised, so the guard in ``tests/errors_test.py`` enforces it.
    """


class InvalidArgumentTypeError(BaseError, TypeError):
    """Raised when an argument is of a type delphi cannot use."""


class InvalidArgumentValueError(BaseError, ValueError):
    """Raised when an argument has the right type but an unusable value."""


class EstimationError(BaseError, ValueError):
    """Raised when the data or problem admits no estimate.

    For example, a singular Gram matrix, an infeasible program, or a
    Hessian with non-positive curvature.
    """


class SamplingBudgetExceeded(EstimationError):
    """Raised when rejection sampling accepts too rarely to finish."""


class NotFittedError(BaseError, RuntimeError):
    """Raised when a model is used before fit, or before the step it needs."""


class BaseWarning(UserWarning):
    """Base class for every warning delphi issues."""


class ConvergenceWarning(BaseWarning):
    """Issued when an optimizer stops before it converges."""


class EstimationWarning(BaseWarning):
    """Issued when an estimate is likely poor, though delphi still returns it."""

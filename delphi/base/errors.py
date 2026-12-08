# Author: pstefanou12@
"""Exceptions and warnings shared across delphi.

Catch ``DelphiError`` for anything delphi raises. Each subclass also
subclasses the builtin exception callers would otherwise expect, so
``except ValueError`` keeps working.
"""


class DelphiError(Exception):
    """Base class for every exception delphi raises."""


class InvalidArgumentTypeError(DelphiError, TypeError):
    """Raised when an argument is of a type delphi cannot use."""


class InvalidArgumentValueError(DelphiError, ValueError):
    """Raised when an argument has the right type but an unusable value."""


class EstimationError(DelphiError, ValueError):
    """Raised when the data or problem admits no estimate.

    For example, a singular Gram matrix, an infeasible program, or a
    Hessian with non-positive curvature.
    """


class SamplingBudgetExceeded(EstimationError):
    """Raised when rejection sampling accepts too rarely to finish."""


class NotFittedError(DelphiError, RuntimeError):
    """Raised when a model is used before fit, or before the step it needs."""


class DelphiWarning(UserWarning):
    """Base class for every warning delphi issues."""


class ConvergenceWarning(DelphiWarning):
    """Issued when an optimizer stops before it converges."""


class EstimationWarning(DelphiWarning):
    """Issued when an estimate is likely poor, though delphi still returns it."""

# Author: pstefanou12@
"""Exceptions shared across delphi."""


class BaseError(Exception):
    """Base of every error delphi raises; catch it to catch them all.

    Abstract: raise a subclass. Each subclass also subclasses the builtin
    error it refines, so ``except ValueError`` and the like still work.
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

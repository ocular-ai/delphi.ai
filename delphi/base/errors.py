# Author: pstefanou12@
"""Exceptions shared across delphi."""


class BaseError(Exception):
    """Base of every error delphi raises; catch it to catch them all.

    Abstract: raise a subclass. Each subclass also subclasses the builtin
    error it refines, so ``except ValueError`` and the like still work.
    """


class SamplingBudgetExceeded(BaseError, ValueError):
    """Raised when rejection sampling accepts too rarely to finish."""


class EstimationWarning(UserWarning):
    """Warns that an estimator fell back to a slower or rougher method."""


class InvalidArgumentTypeError(BaseError, TypeError):
    """Raised when an argument is of a type delphi cannot use.

    For a right-typed argument with a bad value, raise
    InvalidArgumentValueError.
    """


class InvalidArgumentValueError(BaseError, ValueError):
    """Raised when an argument has the right type but an unusable value."""

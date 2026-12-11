# Author: pstefanou12@
"""Exceptions shared across delphi."""


class BaseError(Exception):
    """Base of every error delphi raises; catch it to catch them all.

    Abstract: raise a subclass. Each subclass also subclasses the builtin
    error it refines, so ``except ValueError`` and the like still work.
    """


class SamplingBudgetExceeded(BaseError, ValueError):
    """Raised when rejection sampling accepts too rarely to finish."""


class InvalidArgumentTypeError(BaseError, TypeError):
    """Raised when an argument is of a type delphi cannot use.

    For a right-typed argument with a bad value, raise ValueError.
    """


class ProfilingError(BaseError, RuntimeError):
    """Raised when a profiling or test-timing tool cannot finish."""

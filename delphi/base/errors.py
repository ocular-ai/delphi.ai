# Author: pstefanou12@
"""Exceptions shared across delphi."""


class SamplingBudgetExceeded(ValueError):
    """Raised when rejection sampling accepts too rarely to finish."""


class InvalidArgumentTypeError(TypeError):
    """Raised when an argument is of a type delphi cannot use.

    For a right-typed argument with a bad value, raise ValueError.
    """

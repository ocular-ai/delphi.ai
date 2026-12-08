# Author: pstefanou12@
"""Exceptions shared across delphi."""


class SamplingBudgetExceeded(ValueError):
    """Raised when rejection sampling accepts too rarely to finish."""


class InvalidArgumentError(TypeError):
    """Raised when an argument is of a type delphi cannot use.

    A TypeError, so code that catches those still catches it.
    """

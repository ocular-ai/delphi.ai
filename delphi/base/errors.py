# Author: pstefanou12@
"""Exceptions shared across delphi."""


class SamplingBudgetExceeded(ValueError):
    """Raised when rejection sampling accepts too rarely to finish."""

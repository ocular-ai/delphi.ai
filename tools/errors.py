# Author: pstefanou12@
"""Exceptions the repository tools raise.

The tools are not shipped in the wheel, so their errors live here rather
than in ``delphi.base.errors``, whose ``BaseError`` they still subclass.
"""

from delphi.base import errors


class ProfilingError(errors.BaseError, RuntimeError):
    """Raised when a profiling or test-timing tool cannot finish."""

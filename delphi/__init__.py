# Author: pstefanou12@
"""Delphi: statistics and machine learning in PyTorch."""

from importlib import metadata
import logging

NAME = "delphi"
try:
    __version__ = metadata.version("delphi-ai")
except metadata.PackageNotFoundError:
    # A source checkout on sys.path without `pip install`, as the
    # development environment runs it.
    __version__ = "0+unknown"

# A library must not install handlers of its own; the application decides
# where records go. Callers opt in with logging.basicConfig(level=...).
logging.getLogger(NAME).addHandler(logging.NullHandler())

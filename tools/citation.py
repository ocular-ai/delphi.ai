# Author: pstefanou12@
"""Write the papers of delphi.base.papers into CITATION.cff's references.

Run it with ``just citation`` after changing a paper; a test fails while
CITATION.cff and the papers disagree.
"""

import importlib
import pathlib
import sys

import fire
import yaml  # type: ignore[import-untyped]


def write() -> None:
    """Replace CITATION.cff's references with the papers delphi cites."""
    root = pathlib.Path(__file__).resolve().parent.parent
    # Import this checkout's delphi, not whichever the environment installed.
    sys.path.insert(0, str(root))
    papers = importlib.import_module("delphi.base.papers")

    path = root / "CITATION.cff"
    head = path.read_text().split("references:\n", 1)[0]
    references = yaml.safe_dump(
        {"references": [paper.cff for paper in papers.PAPERS]},
        sort_keys=False,
        allow_unicode=True,
        width=1000,
    )
    path.write_text(head + references)


if __name__ == "__main__":
    fire.Fire(write)

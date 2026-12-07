# Author: pstefanou12@
"""Tests for delphi.base.papers."""

from delphi.base import papers


def _papers() -> dict[str, papers.Paper]:
    return {
        name: value
        for name, value in vars(papers).items()
        if isinstance(value, papers.Paper)
    }


def test_each_paper_is_named_after_its_key():
    assert {name.lower(): paper.key for name, paper in _papers().items()} == {
        paper.key: paper.key for paper in _papers().values()
    }


def test_keys_are_unique():
    keys = [paper.key for paper in _papers().values()]
    assert len(keys) == len(set(keys))

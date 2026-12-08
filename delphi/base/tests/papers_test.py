# Author: pstefanou12@
"""Tests for delphi.base.papers."""

import pathlib
import re
from typing import ClassVar

import pytest
import yaml  # type: ignore[import-untyped]

from delphi.base import papers

_ENTRY = re.compile(r"\A@(\w+)\{(\w+),\n((?:  \w+ += \{.*\},\n)+)\}\Z")
_FIELD = re.compile(r"  (\w+) += \{(.*)\},")
_CITATION = pathlib.Path(__file__).resolve().parents[3] / "CITATION.cff"


def _papers() -> dict[str, papers.Paper]:
    return {
        name: value
        for name, value in vars(papers).items()
        if isinstance(value, papers.Paper)
    }


def _parse(bibtex: str) -> tuple[str, str, dict[str, str]]:
    """Return a single BibTeX entry's type, key and fields."""
    match = _ENTRY.match(bibtex)
    assert match, bibtex
    entry, key, body = match.groups()
    return entry, key, dict(_FIELD.findall(body))


def test_each_paper_is_named_after_its_key():
    assert {name.lower(): paper.key for name, paper in _papers().items()} == {
        paper.key: paper.key for paper in _papers().values()
    }


def test_keys_are_unique():
    keys = [paper.key for paper in _papers().values()]
    assert len(keys) == len(set(keys))


def test_papers_lists_every_paper():
    assert tuple(_papers().values()) == papers.PAPERS


@pytest.mark.parametrize("paper", papers.PAPERS, ids=lambda paper: paper.key)
def test_bibtex_is_one_inproceedings_entry(paper):
    entry, key, fields = _parse(paper.bibtex)
    expected = {
        "author": paper.authors.replace(", ", " and "),
        "title": f"{{{paper.title}}}",
        "booktitle": papers.PROCEEDINGS[paper.venue],
        "year": str(paper.year),
        "url": paper.url,
    }
    if paper.doi:
        expected["doi"] = paper.doi
    assert (entry, key, fields) == ("inproceedings", paper.key, expected)


def test_bibtex_of_an_arxiv_paper_is_a_misc_eprint():
    paper = papers.Paper(
        key="ab24",
        authors="Ann Bee",
        title="A Preprint",
        venue=papers.ARXIV,
        year=2024,
        url="https://arxiv.org/abs/2401.00001",
    )
    assert _parse(paper.bibtex) == (
        "misc",
        "ab24",
        {
            "author": "Ann Bee",
            "title": "{A Preprint}",
            "eprint": "2401.00001",
            "archivePrefix": "arXiv",
            "year": "2024",
            "url": "https://arxiv.org/abs/2401.00001",
        },
    )


def test_citation_cff_lists_every_paper():
    # Rewritten by `just citation`.
    cff = yaml.safe_load(_CITATION.read_text())
    assert cff["references"] == [paper.cff for paper in papers.PAPERS]


def test_cited_by_unions_the_mro_bases_first():
    class Base:
        references: ClassVar[tuple[papers.Paper, ...]] = (
            papers.DGTZ18,
            papers.KTZ19,
        )

    class Child(Base):
        references: ClassVar[tuple[papers.Paper, ...]] = (
            papers.KTZ19,
            papers.LMZ24,
        )

    assert papers.cited_by(Child) == (papers.DGTZ18, papers.KTZ19, papers.LMZ24)

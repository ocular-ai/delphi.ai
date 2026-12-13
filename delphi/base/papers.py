# Author: pstefanou12@
"""The papers whose algorithms delphi's models implement.

A model names its papers in a ``references`` class attribute, a tuple of the
records here; a subclass cites its bases' papers too. They are metadata of
the model, like its docstring: ``tools/export_api.py`` copies them into the
API manifest, so the docs read them from the library, never the reverse.

Usage::

    from delphi.base import papers
    from delphi.distributions.truncated import truncated_multivariate_normal

    model = truncated_multivariate_normal.TruncatedMultivariateNormal
    for paper in papers.cited_by(model):
        print(paper.bibtex)
"""

import dataclasses
from typing import Any, Optional

# BibTeX booktitles, by venue. arXiv, the one venue without proceedings,
# makes a @misc entry instead.
PROCEEDINGS = {
    "AISTATS": (
        "Proceedings of the International Conference on Artificial "
        "Intelligence and Statistics (AISTATS)"
    ),
    "COLT": "Proceedings of the Conference on Learning Theory (COLT)",
    "FOCS": (
        "Proceedings of the IEEE Symposium on Foundations of Computer Science (FOCS)"
    ),
    "ICLR": "International Conference on Learning Representations (ICLR)",
    "NeurIPS": "Advances in Neural Information Processing Systems (NeurIPS)",
    "STOC": "Proceedings of the ACM Symposium on Theory of Computing (STOC)",
}
ARXIV = "arXiv"
_ARXIV_ABS = "https://arxiv.org/abs/"


@dataclasses.dataclass(frozen=True)
class Paper:
    """A published paper a model implements.

    Attributes:
        key: Short citation key: first letters of the authors, then the year.
        authors: The authors, comma separated, each as "Given Family".
        title: The title.
        venue: Where it appeared: a key of ``PROCEEDINGS``, or ``ARXIV``.
        year: The year it appeared.
        url: Where to read it; for an ``ARXIV`` paper, its arXiv abstract.
        doi: The DOI of the published version, when it has one.
    """

    key: str
    authors: str
    title: str
    venue: str
    year: int
    url: str
    doi: Optional[str] = None

    @property
    def bibtex(self) -> str:
        """The paper's BibTeX entry, keyed by ``key``."""
        fields = {
            "author": " and ".join(self.authors.split(", ")),
            # Double braces keep the title's capitalization.
            "title": f"{{{self.title}}}",
        }
        if self.venue == ARXIV:
            entry = "misc"
            fields["eprint"] = self.url.removeprefix(_ARXIV_ABS)
            fields["archivePrefix"] = "arXiv"
        else:
            entry = "inproceedings"
            fields["booktitle"] = PROCEEDINGS[self.venue]
        fields["year"] = str(self.year)
        fields["url"] = self.url
        if self.doi:
            fields["doi"] = self.doi
        width = max(map(len, fields))
        lines = [f"  {name:<{width}} = {{{value}}}," for name, value in fields.items()]
        return "\n".join([f"@{entry}{{{self.key},", *lines, "}"])

    @property
    def cff(self) -> dict[str, Any]:
        """The paper as a CITATION.cff reference."""
        reference: dict[str, Any] = {
            "type": "generic" if self.venue == ARXIV else "conference-paper",
            "title": self.title,
            "authors": [
                {
                    "family-names": name.rsplit(" ", 1)[1],
                    "given-names": name.rsplit(" ", 1)[0],
                }
                for name in self.authors.split(", ")
            ],
            "year": self.year,
            "url": self.url,
        }
        if self.venue != ARXIV:
            reference["collection-title"] = PROCEEDINGS[self.venue]
            reference["conference"] = {"name": self.venue}
        if self.doi:
            reference["doi"] = self.doi
        return reference


def cited_by(cls: type) -> tuple[Paper, ...]:
    """Return the papers a class and its bases cite, bases' first."""
    cited = (
        paper
        for klass in reversed(cls.__mro__)
        for paper in vars(klass).get("references", ())
    )
    return tuple(dict.fromkeys(cited))


DGTZ18 = Paper(
    key="dgtz18",
    authors=(
        "Constantinos Daskalakis, Themis Gouleakis, Christos Tzamos, Manolis Zampetakis"
    ),
    title="Efficient Statistics, in High Dimensions, from Truncated Samples",
    venue="FOCS",
    year=2018,
    url="https://arxiv.org/abs/1809.03986",
    doi="10.1109/FOCS.2018.00067",
)

DGTZ19 = Paper(
    key="dgtz19",
    authors=(
        "Constantinos Daskalakis, Themis Gouleakis, Christos Tzamos, Manolis Zampetakis"
    ),
    title="Computationally and Statistically Efficient Truncated Regression",
    venue="COLT",
    year=2019,
    url="https://arxiv.org/abs/2010.12000",
)

KTZ19 = Paper(
    key="ktz19",
    authors="Vasilis Kontonis, Christos Tzamos, Manolis Zampetakis",
    title="Efficient Truncated Statistics with Unknown Truncation",
    venue="FOCS",
    year=2019,
    url="https://arxiv.org/abs/1908.01034",
    doi="10.1109/FOCS.2019.00093",
)

DRZ20 = Paper(
    key="drz20",
    authors="Constantinos Daskalakis, Dhruv Rohatgi, Manolis Zampetakis",
    title="Truncated Linear Regression in High Dimensions",
    venue="NeurIPS",
    year=2020,
    url="https://arxiv.org/abs/2007.14539",
)

IZD20 = Paper(
    key="izd20",
    authors="Andrew Ilyas, Emmanouil Zampetakis, Constantinos Daskalakis",
    title=(
        "A Theoretical and Practical Framework for Regression and "
        "Classification from Truncated Samples"
    ),
    venue="AISTATS",
    year=2020,
    url="https://proceedings.mlr.press/v108/ilyas20a.html",
)

DSYZ21 = Paper(
    key="dsyz21",
    authors=(
        "Constantinos Daskalakis, Patroklos Stefanou, Rui Yao, Manolis Zampetakis"
    ),
    title="Efficient Truncated Linear Regression with Unknown Noise Variance",
    venue="NeurIPS",
    year=2021,
    url="https://arxiv.org/abs/2208.12042",
)

DKTZ21 = Paper(
    key="dktz21",
    authors=(
        "Constantinos Daskalakis, Vasilis Kontonis, Christos Tzamos, Manolis Zampetakis"
    ),
    title=("A Statistical Taylor Theorem and Extrapolation of Truncated Densities"),
    venue="COLT",
    year=2021,
    url="https://arxiv.org/abs/2106.15908",
)

LWZ23 = Paper(
    key="lwz23",
    authors="Jane H. Lee, Andre Wibisono, Manolis Zampetakis",
    title="Learning Exponential Families from Truncated Samples",
    venue="NeurIPS",
    year=2023,
    url=(
        "https://proceedings.neurips.cc/paper_files/paper/2023/hash/"
        "6d5f304fb4ed0243851e41699dca4287-Abstract-Conference.html"
    ),
    doi="10.52202/075280-1513",
)

LMZ24 = Paper(
    key="lmz24",
    authors="Jane H. Lee, Anay Mehrotra, Manolis Zampetakis",
    title=(
        "Efficient Statistics With Unknown Truncation, Polynomial Time "
        "Algorithms, Beyond Gaussians"
    ),
    venue="FOCS",
    year=2024,
    url="https://arxiv.org/abs/2410.01656",
    doi="10.1109/FOCS61266.2024.00066",
)

P21 = Paper(
    key="p21",
    authors="Orestis Plevrakis",
    title="Learning from Censored and Dependent Data: The case of Linear Dynamics",
    venue="COLT",
    year=2021,
    url="https://arxiv.org/abs/2104.05087",
)

LMZ26 = Paper(
    key="lmz26",
    authors="Jane H. Lee, Anay Mehrotra, Manolis Zampetakis",
    title="Smoothed Analysis of Learning from Positive Samples",
    venue="STOC",
    year=2026,
    url="https://arxiv.org/abs/2504.10428",
    doi="10.1145/3798129.3800725",
)

KKT25 = Paper(
    key="kkt25",
    authors="Konstantinos Karatapanis, Vasilis Kontonis, Christos Tzamos",
    title="Oracle Efficient Truncated Statistics",
    venue="ICLR",
    year=2025,
    url="https://openreview.net/forum?id=ZS7UEI3vG5",
)

PAPERS = tuple(value for value in list(globals().values()) if isinstance(value, Paper))

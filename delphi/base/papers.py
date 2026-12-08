# Author: pstefanou12@
"""The papers whose algorithms delphi's models implement.

A model names its papers in a ``references`` class attribute, a tuple of the
records here; a subclass cites its bases' papers too. They are metadata of
the model, like its docstring: ``tools/export_api.py`` copies them into the
API manifest, so the docs read them from the library, never the reverse.
"""

import dataclasses


@dataclasses.dataclass(frozen=True)
class Paper:
    """A published paper a model implements.

    Attributes:
        key: Short citation key: first letters of the authors, then the year.
        authors: The authors, comma separated.
        title: The title.
        venue: Where it appeared.
        year: The year it appeared.
        url: Where to read it.
    """

    key: str
    authors: str
    title: str
    venue: str
    year: int
    url: str


DGTZ18 = Paper(
    key="dgtz18",
    authors=(
        "Constantinos Daskalakis, Themis Gouleakis, Christos Tzamos, Manolis Zampetakis"
    ),
    title="Efficient Statistics, in High Dimensions, from Truncated Samples",
    venue="FOCS",
    year=2018,
    url="https://arxiv.org/abs/1809.03986",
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
)

LMZ24 = Paper(
    key="lmz24",
    authors="Jane H. Lee, Anay Mehrotra, Manolis Zampetakis",
    title=(
        "Efficient Statistics With Unknown Truncation, Polynomial Time "
        "Algorithms, Beyond Gaussians"
    ),
    venue="arXiv",
    year=2024,
    url="https://arxiv.org/abs/2410.01656",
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
)

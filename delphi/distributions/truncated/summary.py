# Author: pstefanou12@
"""Plain-text report on a fitted truncated exponential family distribution.

The report covers how the optimization went, not inference: there are no
standard errors or p-values, since neither analysis the library follows gives
an asymptotic distribution for the estimate.
"""

from delphi.algorithms import summary as algorithm_summary
from delphi.optim.lr_scheduler import fisher
from delphi.utils import constants

# Longer vectors are cut to their first few entries.
MAX_ENTRIES = 6

WIDTH = 72


def render(model) -> str:
    """Return the report for a fitted model.

    Args:
        model: A fitted ``TruncatedExponentialFamilyDistribution``.

    Returns:
        The report, ready to print.

    Raises:
        RuntimeError: If the model has not been fit.
    """
    if model.procedure is None:
        raise RuntimeError(f"{type(model).__name__} has not been fit; call fit first.")
    mass = model.mass_on_set(model.avg_params)
    return frame(
        str(model),
        [
            ("Model and data", _data(model)),
            (
                "Optimization",
                algorithm_summary.optimization(
                    model.procedure, model.trainer.plan.algorithm
                ),
            ),
            ("Estimates", _estimates(model)),
            (
                "Truncation and curvature at the averaged estimate",
                _curvature(model, mass),
            ),
        ],
    )


def frame(title: str, sections: list[tuple[str, list[tuple[str, str]]]]) -> str:
    """Lay out titled sections of labelled rows as one report.

    Args:
        title: The report's heading, usually the model's name.
        sections: Each section's title and its (label, value) rows.

    Returns:
        The report, ready to print.
    """
    lines = ["=" * WIDTH, f" {title}", "=" * WIDTH]
    for heading, rows in sections:
        lines += ["", f" {heading}", " " + "-" * (WIDTH - 1)]
        lines += [f"   {label:<30}{value}" for label, value in rows]
    lines.append("=" * WIDTH)
    return "\n".join(lines)


def _data(model) -> list[tuple[str, str]]:
    radius = model.procedure.final.metrics["radius"]
    alpha = (
        "not given; radius from min_radius"
        if model.alpha is None
        else f"{model.alpha:.4f}"
    )
    return [
        ("dimensions", str(model.dims)),
        ("observed samples", str(model.n_samples_)),
        ("survival mass (alpha)", alpha),
        ("final radius", "none" if radius is None else f"{radius:.4f}"),
    ]


def _estimates(model) -> list[tuple[str, str]]:
    rows = []
    for suffix in model.estimate_suffixes:
        for name in constants.Estimator:
            rows.append(
                (f"{name}_{suffix}", tensor(getattr(model, f"{name}_{suffix}")))
            )
    return rows


def _curvature(model, mass: float) -> list[tuple[str, str]]:
    rows = [("mass on the truncation set", f"{mass:.4f}")]
    if model.alpha is not None:
        rows.append(("  against alpha", f"{model.alpha:.4f}"))
    try:
        mu, smoothness = fisher.FisherLR.spectrum(
            model.hessian(model.avg_params), model.independent_coordinates
        )
    except ValueError as error:
        rows.append(("curvature", f"skipped: {error}"))
        return rows
    rows += [
        ("smallest curvature (mu)", f"{mu:.4e}"),
        ("largest curvature (L)", f"{smoothness:.4e}"),
        ("condition number (L / mu)", f"{smoothness / mu:.3e}" if mu > 0 else "inf"),
    ]
    return rows


def tensor(value) -> str:
    """Format a tensor compactly, cutting long vectors to their head."""
    if value is None:
        return "n/a"
    value = value.detach()
    if value.dim() == 2 and value.size(0) == value.size(1) and value.size(0) <= 4:
        rows = (", ".join(f"{float(x):.4f}" for x in row) for row in value)
        return "[" + "; ".join(rows) + "]"
    flat = value.flatten()
    shown = ", ".join(f"{float(x):.4f}" for x in flat[:MAX_ENTRIES])
    more = f", ... ({flat.numel()} total)" if flat.numel() > MAX_ENTRIES else ""
    return f"({shown}{more})"

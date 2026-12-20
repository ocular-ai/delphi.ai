# Author: pstefanou12@
"""Shared optimization rows for fitted estimators."""

from typing import Optional, Union

import torch as ch

from delphi.algorithms import base
import delphi.training
from delphi.utils import constants


def optimization(
    procedure: delphi.training.ProcedureResult, algorithm: type[base.Algorithm]
) -> list[tuple[str, str]]:
    """Return the rows describing how a procedure's descent went.

    Args:
        procedure: Completed warm start and main phases.
        algorithm: The class that ran them; its ``summary_rows`` follow the
            rows every algorithm shares.

    Returns:
        Rows for the optimization report.
    """
    final = procedure.final
    config = final.config
    rows = [
        ("algorithm", final.algorithm),
        ("steps", f"{procedure.iterations} over {len(procedure.phases)} phase(s)"),
        (
            "stop reason",
            f"{procedure.stop_reason}, last phase {_stop_reason(final)}",
        ),
        ("wall time", f"{procedure.seconds:.2f}s"),
        (
            "final train loss",
            scalar(final.train_losses[-1] if len(final.train_losses) else None),
        ),
        ("final validation loss", scalar(final.final_loss)),
    ]
    if "optimizer" in final.updates:
        section = next(iter(config.optimizer_sections.values()))
        lr = getattr(section, "lr", None)
        rows[1:1] = [
            ("optimizer", section.name if lr is None else f"{section.name}, lr {lr:g}"),
            ("scheduler", section.scheduler.name if section.scheduler else "constant"),
        ]
    warm = procedure.warm_start
    if warm is not None:
        rows.insert(
            3,
            (
                str(constants.StageKind.WARM_START),
                f"{warm.iterations} steps, stopped on {_stop_reason(warm)}",
            ),
        )
    if len(final.grad_norms):
        rows.append(("final gradient norm", f"{float(final.grad_norms[-1]):.4e}"))
    rows.extend(algorithm.summary_rows(procedure))
    return rows


def scalar(value: Optional[Union[ch.Tensor, float]]) -> str:
    """Format a scalar tensor or float, or n/a for None."""
    return "n/a" if value is None else f"{float(value):.6f}"


def _stop_reason(run: delphi.training.RunResult) -> str:
    """Return what ended run: the criterion met, else the budget reached."""
    if run.convergence is not None:
        return str(run.convergence)
    return f"{run.limit} limit" if run.limit is not None else "n/a"

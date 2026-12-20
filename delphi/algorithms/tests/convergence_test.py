# Author: pstefanou12@
"""Stopping criteria on synthetic metric sequences."""

import math

import pytest

from delphi.algorithms import convergence
from delphi.base.errors import EstimationError, InvalidArgumentValueError


def _run(criterion, sequence):
    """Return the index of the first met check, or None."""
    for i, metrics in enumerate(sequence):
        if criterion.check(metrics) is not None:
            return i
    return None


def _norms(*values):
    return [{"grad_norm": value} for value in values]


def test_gradient_norm_needs_a_full_window_below_tolerance():
    assert _run(convergence.GradientNorm(0.1, 2), _norms(0.0, 1.0, 0.1, 0.05)) == 3
    criterion = convergence.GradientNorm(tol=0.1, window=2)
    criterion.check({"grad_norm": 0.0})
    met = criterion.check({"grad_norm": 0.1})
    assert met.criterion is convergence.StopCriterion.GRADIENT_NORM
    assert met.value == pytest.approx(0.05)
    assert met.tolerance == 0.1 and met.steps == 2 and met.converged


def test_gradient_norm_is_not_met_at_the_tolerance_or_above():
    assert _run(convergence.GradientNorm(0.1, 1), _norms(0.1, 5.0)) is None
    assert _run(convergence.GradientNorm(), _norms(*[1.0] * 9)) is None


def test_decrement_is_met_at_the_tolerance():
    sequence = [
        {"squared_decrement": 1.0, "repaired": 0.0},
        {"squared_decrement": 0.5, "repaired": 0.0},
    ]
    assert _run(convergence.Decrement(0.5), sequence) == 1


def test_decrement_ignores_a_repaired_solve():
    criterion = convergence.Decrement(1.0)
    assert criterion.check({"squared_decrement": 0.0, "repaired": 1.0}) is None
    assert criterion.check({"squared_decrement": 0.0, "repaired": 0.0}).converged


def test_decrement_reads_a_callable_tolerance_before_each_step():
    tolerances = iter([0.0, 10.0])
    criterion = convergence.Decrement(lambda: next(tolerances))
    metrics = {"squared_decrement": 4.0, "repaired": 0.0}
    criterion.begin_step()
    assert criterion.check(metrics) is None
    criterion.begin_step()
    assert criterion.check(metrics).tolerance == 10.0


def test_decrement_none_reads_the_models_tolerance_at_each_check():
    state = {"tolerance": 1.0}
    criterion = convergence.Decrement(None, default=lambda: state["tolerance"])
    metrics = {"squared_decrement": 4.0, "repaired": 0.0}
    assert criterion.check(metrics) is None
    state["tolerance"] = 5.0
    assert criterion.check(metrics).tolerance == 5.0


def test_decrement_without_any_tolerance_is_rejected():
    with pytest.raises(InvalidArgumentValueError):
        convergence.Decrement(None)


@pytest.mark.parametrize("value", [math.nan, math.inf, -1.0])
def test_decrement_rejects_an_invalid_tolerance_before_the_step(value):
    with pytest.raises(InvalidArgumentValueError, match="tolerance"):
        convergence.Decrement(value).begin_step()


def test_loss_change_compares_consecutive_losses():
    losses = [{"loss": v} for v in (5.0, 3.0, 2.95, 2.0)]
    assert _run(convergence.LossChange(tol=0.1), losses) == 2
    assert _run(convergence.LossChange(0.1), [{"loss": 1.0}]) is None


@pytest.mark.parametrize(
    "criterion",
    [convergence.GradientNorm(), convergence.Decrement(1.0), convergence.LossChange()],
)
def test_a_missing_metric_raises_instead_of_never_stopping(criterion):
    with pytest.raises(InvalidArgumentValueError, match="not exported"):
        criterion.check({"unrelated": 0.0})


@pytest.mark.parametrize("value", [math.nan, math.inf])
@pytest.mark.parametrize(
    "build, metrics, name",
    [
        (lambda: convergence.GradientNorm(tol=0.1, window=1), {}, "grad_norm"),
        (lambda: convergence.Decrement(1.0), {"repaired": 0.0}, "squared_decrement"),
        (lambda: convergence.LossChange(tol=0.1), {}, "loss"),
    ],
)
def test_a_nonfinite_metric_is_a_numerical_failure(build, metrics, name, value):
    criterion = build()
    if name == "loss":
        criterion.check({"loss": 1.0})
    if isinstance(criterion, convergence.Decrement):
        criterion.begin_step()
    with pytest.raises(EstimationError, match="nonfinite"):
        criterion.check({**metrics, name: value})


@pytest.mark.parametrize(
    "build, args",
    [
        (convergence.GradientNorm, {"tol": -1.0}),
        (convergence.GradientNorm, {"window": 0}),
        (convergence.LossChange, {"tol": -1.0}),
    ],
)
def test_invalid_arguments(build, args):
    with pytest.raises(InvalidArgumentValueError):
        build(**args)


def test_the_description_names_the_test_and_its_outcome():
    met = convergence.Convergence(True, convergence.StopCriterion.DECREMENT, 1, 2, 3)
    assert "<= tolerance" in str(met) and "after 3 steps" in str(met)
    model = convergence.Convergence(
        True, convergence.StopCriterion.MODEL, 0, 0, 1, message="duality_gap"
    )
    assert str(model) == "duality_gap"

# Author: pstefanou12@
"""The multiplier search on a one-dimensional problem with a known optimum.

The problem is ``min_c |c|  s.t.  max(1 - c, 0) <= rho``, whose optimum is
``c = 1 - rho``. Its Lagrangian ``|c| + lambda max(1 - c, 0)`` is minimized
at c = 0 below lambda = 1 and at c = 1 above it.
"""

import dataclasses
from types import SimpleNamespace

import pytest
import torch as ch

from delphi.algorithms import convergence, multiplier_search

RHO = 0.1
RUN = SimpleNamespace(iterations=1)


def _lagrangian(multiplier: float, **diagnostics) -> multiplier_search.Fit:
    point = 0.0 if multiplier < 1.0 else 1.0
    return multiplier_search.Fit(
        ch.tensor([point]), abs(point), max(1.0 - point, 0.0), **diagnostics
    )


def _search(solve=_lagrangian, **options):
    options = {"start": ch.zeros(1), **options}
    return multiplier_search.MultiplierSearch(solve, rho=RHO, **options)


def _phase(search):
    """Run one phase: solve, evaluate, and prepare the next if unmet."""
    search.solve()
    met = search.evaluate(RUN)  # type: ignore[arg-type]
    if met is None:
        search.prepare_next()
    return met


def test_the_first_solve_is_at_one_over_rho():
    search = _search()
    assert search.multiplier == pytest.approx(1.0 / RHO)
    assert _phase(search) is None
    assert search.multiplier == pytest.approx(1.0)


def test_the_search_meets_at_the_kink_and_combines_the_bracket():
    search = _search()
    phases = 1
    while (met := _phase(search)) is None:
        phases += 1
    assert phases == 2
    assert met.converged
    assert met.criterion is convergence.StopCriterion.MODEL
    assert met.message == "multiplier"
    # low = (c 0, shortfall 1), high = (c 1, shortfall 0): weight rho on low.
    ch.testing.assert_close(search.combination(), ch.tensor([1.0 - RHO]))


def test_a_first_solve_no_better_than_zero_ends_the_search():
    def stuck(multiplier: float) -> multiplier_search.Fit:
        return multiplier_search.Fit(ch.tensor([0.0]), 0.0, 1.0)

    met = _phase(_search(stuck))
    assert met is not None and met.converged


def test_a_failed_inner_solve_is_used_and_counted():
    """An inner solve at its iteration limit still narrows the bracket.

    Its fit is approximate, not wrong: stopping the search on it, rather than
    using it, made the learned sets worse. The search counts it and reports
    the count when it stops.
    """
    calls = []

    def flaky(multiplier: float) -> multiplier_search.Fit:
        calls.append(multiplier)
        return _lagrangian(multiplier, converged=len(calls) != 2, gap=3e-2)

    search = _search(flaky)
    met = None
    while met is None:
        met = _phase(search)
    clean = _search()
    expected = None
    while expected is None:
        expected = _phase(clean)
    assert search.failures == 1 and search.worst_gap == 3e-2
    assert met.converged
    assert "1 of" in str(met) and "3.00e-02" in str(met)
    assert ch.allclose(search.combination(), clean.combination())


def test_evaluate_needs_a_solve_and_the_search_is_never_settled():
    search = _search()
    with pytest.raises(ValueError, match="solve"):
        search.evaluate(RUN)  # type: ignore[arg-type]
    assert search.settled(RUN) is None  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no solve"):
        search.combination()


@pytest.mark.parametrize("options", [{"tolerance": 0.0}, {"rho": 0.0}, {"rho": 1.0}])
def test_rejects_bad_options(options):
    options = {"rho": RHO, "start": ch.zeros(1), **options}
    with pytest.raises(ValueError):
        multiplier_search.MultiplierSearch(_lagrangian, **options)


def test_an_infeasible_first_solve_raises_the_multiplier_until_feasible():
    calls = []

    def short_first(multiplier: float) -> multiplier_search.Fit:
        calls.append(multiplier)
        if len(calls) == 1:
            return multiplier_search.Fit(ch.tensor([0.5]), 0.5, 0.5, converged=False)
        return _lagrangian(multiplier)

    search = _search(short_first)
    met = None
    while met is None:
        met = _phase(search)
    assert calls[1] == 2 * calls[0]
    assert met.converged
    combination = float(search.combination())
    assert max(1.0 - combination, 0.0) <= RHO + 1e-6


def test_a_search_with_no_feasible_solve_returns_the_last_fit():
    def never_feasible(multiplier: float) -> multiplier_search.Fit:
        return multiplier_search.Fit(ch.tensor([0.5]), 0.5, 0.5, converged=False)

    search = _search(never_feasible)
    for _ in range(3):
        assert _phase(search) is None
    assert search.high is None
    assert float(search.combination()) == 0.5


def test_the_bracket_lives_on_the_device_of_its_start():
    """The meta device stands in for a GPU: it refuses to mix with the CPU."""

    def solve(multiplier):
        fit = _lagrangian(multiplier)
        return dataclasses.replace(fit, coefficients=fit.coefficients.to("meta"))

    search = _search(solve, start=ch.zeros(1, device="meta"))
    _phase(search)
    assert search.combination().device.type == "meta"


def test_a_restored_search_continues_where_it_stopped():
    straight = _search()
    assert _phase(straight) is None
    restored = _search()
    restored.load_state_dict(straight.state_dict(), None)
    assert restored.multiplier == straight.multiplier
    met = _phase(straight)
    assert met is not None and _phase(restored) == met
    assert restored.combination().equal(straight.combination())

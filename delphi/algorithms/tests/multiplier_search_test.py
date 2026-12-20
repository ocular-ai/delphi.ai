# Author: pstefanou12@
"""The multiplier search on a one-dimensional problem with a known optimum.

The problem is ``min_c |c|  s.t.  max(1 - c, 0) <= rho``, whose optimum is
``c = 1 - rho``. Its Lagrangian ``|c| + lambda max(1 - c, 0)`` is minimized
at c = 0 below lambda = 1 and at c = 1 above it.
"""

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
    return multiplier_search.MultiplierSearch(solve, rho=RHO, dimension=1, **options)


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


@pytest.mark.parametrize("failing_phase", [1, 2])
def test_a_failed_inner_solve_is_a_stop_that_is_not_convergence(failing_phase):
    calls = []

    def flaky(multiplier: float) -> multiplier_search.Fit:
        calls.append(multiplier)
        return _lagrangian(
            multiplier,
            converged=len(calls) != failing_phase,
            gap=3e-2,
            iterations=7,
        )

    search = _search(flaky)
    met = _phase(search)
    if failing_phase == 2:
        assert met is None
        met = _phase(search)
    assert met is not None and not met.converged
    assert "did not converge after 7 iterations" in str(met)
    assert "gap 3.00e-02" in str(met)


def test_a_failed_solve_stays_out_of_the_bracket():
    calls = []

    def flaky(multiplier: float) -> multiplier_search.Fit:
        calls.append(multiplier)
        return _lagrangian(multiplier, converged=len(calls) == 1)

    search = _search(flaky)
    assert _phase(search) is None
    feasible = search.high
    met = _phase(search)
    assert met is not None and not met.converged
    assert search.high is feasible and search.low.shortfall == 1.0


def test_evaluate_needs_a_solve_and_the_search_is_never_settled():
    search = _search()
    with pytest.raises(ValueError, match="solve"):
        search.evaluate(RUN)  # type: ignore[arg-type]
    assert search.settled(RUN) is None  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no solve"):
        search.combination()


@pytest.mark.parametrize("options", [{"tolerance": 0.0}, {"rho": 0.0}, {"rho": 1.0}])
def test_rejects_bad_options(options):
    options = {"rho": RHO, "dimension": 1, **options}
    with pytest.raises(ValueError):
        multiplier_search.MultiplierSearch(_lagrangian, **options)

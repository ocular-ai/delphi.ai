# Author: pstefanou12@
"""The draw budget's growth and noise floor, computed by hand."""

import pytest

from delphi.sampling import draw_budget


def test_draws_double_only_at_the_noise_floor_and_stop_at_the_limit():
    budget = draw_budget.DrawBudget(100, limit=350)
    # One parameter at 100 draws: the floor is 2 / 100.
    assert not budget.grow(0.05, num_params=1)
    assert budget.draws == 100
    assert budget.grow(0.02, num_params=1)
    assert budget.draws == 200
    assert budget.grow(0.0, num_params=1)
    assert budget.draws == 350
    assert not budget.grow(0.0, num_params=1)


def test_draws_double_when_the_decrement_fails_to_halve():
    # Every decrement is above the floors, 2 / 100 and 2 / 200.
    budget = draw_budget.DrawBudget(100, limit=1000)
    assert not budget.grow(0.8, num_params=1)
    assert not budget.grow(0.4, num_params=1)
    assert budget.grow(0.3, num_params=1)
    assert budget.draws == 200
    assert not budget.grow(0.1, num_params=1)


def test_the_tolerance_rises_to_the_noise_floor_only_at_the_limit():
    assert draw_budget.DrawBudget(100, limit=200).attainable(1e-4, 1) == 1e-4
    spent = draw_budget.DrawBudget(200, limit=200)
    assert spent.attainable(1e-4, 1) == pytest.approx(2 / 200)
    assert spent.attainable(0.5, 1) == 0.5


def test_a_budget_needs_a_draw():
    with pytest.raises(ValueError, match="positive"):
        draw_budget.DrawBudget(0, limit=1)

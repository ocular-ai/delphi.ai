# Author: pstefanou12@
"""How a projected model's phases section layers an estimator's defaults."""

import pytest

from delphi.configs import base
from delphi.configs.algorithms import phases
from delphi.configs.models import projected


class _Wide(projected.ProjectedModelConfig):
    widening_defaults = {"rate": 3.0, "max_radius": 7.0}


def _widening(
    config: projected.ProjectedModelConfig,
) -> phases.WideningSublevelConfig:
    assert isinstance(config.phases, phases.WideningSublevelConfig)
    return config.phases


def test_explicit_fields_win_over_the_estimators_defaults():
    section = _widening(_Wide(phases={"name": "widening_sublevel", "rate": 2.0}))
    assert (section.rate, section.max_radius) == (2.0, 7.0)
    assert _widening(_Wide()).rate == 3.0


def test_a_name_selects_a_policy_and_an_unknown_one_raises():
    assert isinstance(_Wide(phases="single").phases, phases.SinglePhaseConfig)
    with pytest.raises(ValueError, match="phases"):
        _Wide(phases="unknown")


def test_conversion_keeps_explicit_fields_and_takes_the_new_defaults():
    given = projected.ProjectedModelConfig(
        phases={"name": "widening_sublevel", "rate": 2.0}
    )
    section = _widening(base.resolve(_Wide, given))
    assert (section.rate, section.max_radius) == (2.0, 7.0)

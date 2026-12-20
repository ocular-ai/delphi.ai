# Author: pstefanou12@
"""Contracts for execution settings and batch results."""

import dataclasses

import pytest
import torch as ch

from delphi.base.errors import InvalidArgumentValueError
from delphi.configs import base
import delphi.training


def test_run_settings_exclude_algorithm_and_model_fields():
    config = base.DelphiConfig(iterations=2, optimizer="adam", patience=3)
    settings = delphi.training.RunSettings.from_config(config)
    config.iterations = 10
    assert settings.iterations == 2
    assert not hasattr(settings, "optimizer")
    assert not hasattr(settings, "patience")
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.iterations = 4


@pytest.mark.parametrize("loss", [ch.zeros(2), ch.tensor(1.0, requires_grad=True)])
def test_loss_must_be_a_detached_scalar(loss):
    with pytest.raises(InvalidArgumentValueError, match="detached scalar"):
        delphi.training.StepResult(loss=loss)


@pytest.mark.parametrize("count", [-1, 0.5, True])
def test_completed_update_counts_are_nonnegative_integers(count):
    with pytest.raises(InvalidArgumentValueError, match="counts"):
        delphi.training.StepResult(updates={"optimizer": count})


def test_losses_by_role_sum_to_the_step_loss_unless_it_is_given():
    losses = {"generator": ch.tensor(1.5), "discriminator": ch.tensor(0.5)}
    assert delphi.training.StepResult(losses=losses).loss.item() == 2.0
    given = delphi.training.StepResult(loss=ch.tensor(9.0), losses=losses)
    assert given.loss.item() == 9.0
    with pytest.raises(InvalidArgumentValueError, match="detached scalar"):
        delphi.training.StepResult(losses={"a": ch.ones(2)})

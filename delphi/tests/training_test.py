# Author: pstefanou12@
"""Contracts for execution settings and batch results."""

import dataclasses

import pytest
import torch as ch

from delphi import training
from delphi.base import errors
from delphi.configs import base
from delphi.utils import constants


def test_run_settings_exclude_algorithm_and_model_fields():
    config = base.DelphiConfig(iterations=2, optimizer="adam", patience=3)
    settings = training.RunSettings.from_config(config)
    config.iterations = 10
    assert settings.iterations == 2
    assert not hasattr(settings, "optimizer")
    assert not hasattr(settings, "patience")
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.iterations = 4


@pytest.mark.parametrize("loss", [ch.zeros(2), ch.tensor(1.0, requires_grad=True)])
def test_loss_must_be_a_detached_scalar(loss):
    with pytest.raises(errors.InvalidArgumentValueError, match="detached scalar"):
        training.StepResult(loss=loss)


@pytest.mark.parametrize("count", [-1, 0.5, True])
def test_completed_update_counts_are_nonnegative_integers(count):
    with pytest.raises(errors.InvalidArgumentValueError, match="counts"):
        training.StepResult(updates={"optimizer": count})


def test_losses_by_role_sum_to_the_step_loss_unless_it_is_given():
    losses = {"generator": ch.tensor(1.5), "discriminator": ch.tensor(0.5)}
    assert training.StepResult(losses=losses).loss.item() == 2.0
    given = training.StepResult(loss=ch.tensor(9.0), losses=losses)
    assert given.loss.item() == 9.0
    with pytest.raises(errors.InvalidArgumentValueError, match="detached scalar"):
        training.StepResult(losses={"a": ch.ones(2)})


@pytest.mark.parametrize("optimizer, expected", [("sgd", 2.0), ("newton", 3.0)])
def test_only_a_noisy_optimizer_averages_its_iterates(optimizer, expected):
    """Newton converges, so earlier iterates would only bias its estimate."""
    run = training.RunResult(
        stage=constants.StageKind.PHASE,
        phase=1,
        algorithm="",
        config=base.DelphiConfig(optimizer=optimizer, ema_decay=0.5, avg_burn_in=0.0),
        param_history=ch.tensor([[1.0], [3.0]]),
        train_losses=ch.empty(0),
        val_losses=ch.empty(0),
        grad_norms=ch.empty(0),
        best_index=None,
        best_params=None,
        final_params=ch.tensor([3.0]),
        ema_sum=ch.tensor([1.0]),
        ema_steps=1,
        iterations=2,
        epochs=1,
        seconds=0.0,
        metrics={},
    )
    assert run.avg_params.item() == expected
    assert run.ema_params.item() == expected

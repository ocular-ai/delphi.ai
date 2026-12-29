# Author: pstefanou12@
"""Tests for the optimizer sections and the config fields that select them."""

import inspect
from typing import Any, TypeVar

import pydantic
import pytest
from torch import optim
from torch.optim import lr_scheduler

from delphi.configs import base, optimizers, schedulers, stopping
from delphi.configs.distributions.truncated import (
    exponential_family,
    multivariate_normal,
)
from delphi.configs.stats.truncated import regression
from delphi.optim import newton
from delphi.optim.lr_scheduler import fisher, inverse_time

TORCH_TARGETS = {
    "sgd": optim.SGD,
    "adam": optim.Adam,
    "adamw": optim.AdamW,
    "lbfgs": optim.LBFGS,
}
SCHEDULER_TARGETS = {
    "step": lr_scheduler.StepLR,
    "multi_step": lr_scheduler.MultiStepLR,
    "exponential": lr_scheduler.ExponentialLR,
    "cosine": lr_scheduler.CosineAnnealingLR,
    "linear": lr_scheduler.LinearLR,
    "cyclic": lr_scheduler.CyclicLR,
    "reduce_on_plateau": lr_scheduler.ReduceLROnPlateau,
    "inverse_time": inverse_time.InverseTimeLR,
    "fisher": fisher.FisherLR,
}
Config = exponential_family.WarmStartedExponentialFamilyDistributionConfig


_S = TypeVar("_S", bound=schedulers.SchedulerConfig)


def _scheduler(config: optimizers.OptimizerConfig, cls: type[_S]) -> _S:
    """Return a section's scheduler, checked to be a ``cls``."""
    assert isinstance(config.scheduler, cls)
    return config.scheduler


def test_defaults_resolve_to_the_estimators_sgd() -> None:
    """Nothing set gives the estimator's method, rate and schedule."""
    plain = base.DelphiConfig().config_as(optimizers.SGDConfig)
    assert (plain.name, plain.lr) == ("sgd", 0.1)
    assert plain.scheduler is None
    family = Config()
    main = family.config_as(optimizers.SGDConfig)
    assert main.lr == 0.01
    fisher_config = _scheduler(main, schedulers.FisherLRConfig)
    assert fisher_config.refresh_every == 100
    assert not main.model_fields_set
    assert family.optimizer_sections == {"main": main}


def test_a_bare_name_selects_the_method_and_keeps_estimator_defaults() -> None:
    adam = Config(optimizer="Adam").config_as(optimizers.AdamConfig)
    assert (adam.name, adam.lr) == ("adam", 0.01)
    assert isinstance(adam.scheduler, schedulers.FisherLRConfig)
    assert adam.model_fields_set == {"name"}


def test_a_section_overrides_estimator_defaults_per_field() -> None:
    config = Config(
        optimizer={
            "name": "sgd",
            "momentum": 0.9,
            "scheduler": {"name": "fisher", "refresh_every": 5},
        }
    )
    sgd = config.config_as(optimizers.SGDConfig)
    assert (sgd.lr, sgd.momentum) == (0.01, 0.9)
    assert _scheduler(sgd, schedulers.FisherLRConfig).refresh_every == 5
    assert sgd.model_fields_set == {"name", "momentum", "scheduler"}
    constant = Config(optimizer={"name": "sgd", "scheduler": None})
    assert constant.config_as(optimizers.SGDConfig).scheduler is None
    cosine = Config(optimizer={"name": "sgd", "scheduler": "cosine"})
    cosine_config = cosine.config_as(optimizers.SGDConfig)
    assert cosine_config.scheduler == schedulers.CosineLRConfig()


def test_newton_takes_its_method_defaults_over_the_estimators() -> None:
    """No learning rate or schedule, though the estimator sets both."""
    newton_config = Config(optimizer="newton").config_as(optimizers.NewtonConfig)
    assert newton_config.scheduler is None
    assert not hasattr(newton_config, "lr")


@pytest.mark.parametrize(
    "optimizer",
    [
        {"name": "sgd", "betas": (0.9, 0.99)},
        {"name": "adam", "momentum": 0.9},
        {"name": "newton", "lr": 0.1},
        {"name": "lbfgs", "ridge": 1e-6},
        {"name": "sgd", "lr": -1.0},
        {"name": "adam", "betas": (2.0, 0.9)},
        {"name": "sgd", "scheduler": "not_a_scheduler"},
        {"name": "sgd", "scheduler": {"name": "cosine", "gamma": 0.5}},
        {"lr": 0.1},
    ],
)
def test_fields_of_another_method_or_out_of_range_fail(optimizer) -> None:
    with pytest.raises(pydantic.ValidationError):
        base.DelphiConfig(optimizer=optimizer)


def test_sections_validate_in_place_of_a_flat_dict() -> None:
    """Newton's fields drop their prefix inside the section."""
    newton_config = base.DelphiConfig(
        optimizer={
            "name": "newton",
            "max_iter": 7,
            "ridge": 0.0,
            "tolerance_scale": 1.0,
        }
    ).config_as(optimizers.NewtonConfig)
    assert (newton_config.max_iter, newton_config.ridge) == (7, 0.0)
    with pytest.raises(pydantic.ValidationError):
        base.DelphiConfig(optimizer={"name": "newton", "newton_ridge": 0.0})


def test_optimizer_and_optimizers_are_exclusive_and_roles_are_named() -> None:
    config = base.DelphiConfig(
        optimizers={
            "generator": {"name": "adam", "lr": 2e-4},
            "discriminator": {"name": "adam", "lr": 1e-4},
        }
    )
    assert config.optimizer is None
    sections = config.optimizer_sections
    assert sorted(sections) == ["discriminator", "generator"]
    generator = config.config_as(optimizers.AdamConfig, "generator")
    discriminator = config.config_as(optimizers.AdamConfig, "discriminator")
    assert (generator.lr, discriminator.lr) == (2e-4, 1e-4)
    assert sections["generator"] is not sections["discriminator"]
    with pytest.raises(pydantic.ValidationError, match="not both"):
        base.DelphiConfig(optimizer="sgd", optimizers={"main": "sgd"})
    with pytest.raises(pydantic.ValidationError, match="at least one"):
        base.DelphiConfig(optimizers={})


def test_config_as_checks_the_class_and_the_role() -> None:
    config = base.DelphiConfig(optimizer="adam")
    assert config.config_as(optimizers.AdamConfig).name == "adam"
    assert config.config_as(optimizers.LearningRateConfig).lr == 0.1
    with pytest.raises(TypeError, match="not SGDConfig"):
        config.config_as(optimizers.SGDConfig)
    with pytest.raises(KeyError):
        config.config_as(optimizers.AdamConfig, "other")


def test_unregistered_names_keep_their_extra_keys() -> None:
    custom = base.DelphiConfig(
        optimizer={"name": "mine", "lr": 0.3, "rho": 2}
    ).config_as(optimizers.CustomConfig)
    assert (custom.name, custom.lr, custom.model_dump()["rho"]) == ("mine", 0.3, 2)


def test_an_optimizer_field_outside_its_section_raises() -> None:
    """Dropped with a warning, it would train at the default rate instead."""
    for section in ({}, {"optimizer": "sgd"}, {"optimizers": {"main": "sgd"}}):
        with pytest.raises(pydantic.ValidationError, match="lr in the optimizer"):
            base.DelphiConfig.model_validate({**section, "lr": 0.1})


@pytest.mark.parametrize("name", ["newton", "lbfgs"])
def test_closure_methods_reject_amp_and_accumulation(name) -> None:
    for extra in ({"use_amp": True}, {"accumulate_grad_batches": 2}):
        with pytest.raises(pydantic.ValidationError, match="closures"):
            base.DelphiConfig(optimizer=name, **extra)
    base.DelphiConfig(optimizer="adam", use_amp=True)


def test_conflicting_budgets_fail() -> None:
    with pytest.raises(pydantic.ValidationError, match="one budget"):
        Config(epochs=2, iterations=10)
    assert Config(epochs=2).iterations is None


def test_input_dict_and_instances_are_never_mutated() -> None:
    given: dict[str, Any] = {
        "optimizer": {"name": "sgd", "scheduler": "cosine"},
        "epochs": 3,
    }
    snapshot = {"optimizer": {"name": "sgd", "scheduler": "cosine"}, "epochs": 3}
    first = Config.model_validate(given)
    first_config = first.config_as(optimizers.SGDConfig)
    first_config.lr = 5.0
    _scheduler(first_config, schedulers.CosineLRConfig).eta_min = 1.0
    assert given == snapshot
    assert Config.model_validate(given).config_as(optimizers.SGDConfig).lr == 0.01
    copy = first.model_copy()
    copy.config_as(optimizers.SGDConfig).lr = 9.0
    assert first_config.lr == 5.0


def test_newton_resolution_keeps_explicit_budgets() -> None:
    resolved = Config(optimizer={"name": "newton", "max_iter": 12}).training_config()
    assert (resolved.batch_size, resolved.iterations) == (-1, 12)
    assert resolved.epochs is None
    explicit = Config(optimizer="newton", iterations=4, batch_size=8).training_config()
    assert (explicit.batch_size, explicit.iterations) == (8, 4)


def test_estimator_defaults_follow_the_method_that_owns_them() -> None:
    """Regression's Fisher schedule belongs to SGD, not to Adam."""
    sgd = regression.TruncatedRegressionConfig(optimizer="sgd").config_as(
        optimizers.SGDConfig
    )
    assert isinstance(sgd.scheduler, schedulers.FisherLRConfig)
    adam = regression.TruncatedRegressionConfig(optimizer="adam")
    assert adam.config_as(optimizers.AdamConfig).scheduler is None
    lds = regression.TruncatedLinearDynamicalSystemConfig()
    assert lds.config_as(optimizers.OptimizerConfig).scheduler is None


def test_resolved_config_round_trips_through_a_dump() -> None:
    config = Config(optimizer={"name": "adam", "lr": 0.3}, epochs=2)
    again = Config.model_validate(config.model_dump(exclude_unset=True))
    assert again.optimizer_sections == config.optimizer_sections


@pytest.mark.parametrize("name", sorted(TORCH_TARGETS))
def test_kwargs_are_parameters_of_the_torch_class(name) -> None:
    target = TORCH_TARGETS[name]
    emitted = set(optimizers.SCHEMAS[name].model_validate({"name": name}).kwargs())
    assert emitted <= set(inspect.signature(target).parameters)


def test_newton_kwargs_are_its_own_arguments() -> None:
    kwargs = optimizers.NewtonConfig().kwargs()
    assert set(kwargs) == {"damping_threshold", "max_backtracks", "ridge"}
    assert set(kwargs) <= set(inspect.signature(newton.Newton).parameters)


@pytest.mark.parametrize("name", sorted(SCHEDULER_TARGETS))
def test_scheduler_kwargs_are_parameters_of_the_torch_class(name) -> None:
    target = SCHEDULER_TARGETS[name]
    emitted = set(schedulers.SCHEMAS[name].model_validate({"name": name}).kwargs())
    # FisherLR reads its curvature through a callable and takes the rest.
    assert emitted <= set(inspect.signature(target).parameters)


def test_newton_rejects_gradient_clipping() -> None:
    """A clipped gradient would shrink the decrement that certifies convergence."""
    with pytest.raises(pydantic.ValidationError, match="max_grad_norm"):
        base.DelphiConfig(optimizer="newton", max_grad_norm=1.0)


def test_newton_skips_the_refinement_unless_it_is_requested() -> None:
    """Newton's own steps already end at the MLE the refinement seeks."""
    config = regression.TruncatedRegressionConfig
    assert config(optimizer="newton").training_config().newton_steps == 0
    explicit = config(optimizer="newton", newton_steps=3).training_config()
    assert explicit.newton_steps == 3


def test_the_refinement_drops_the_fits_stopping_criteria() -> None:
    """The refinement's SGD exports no decrement for them to read."""
    config = regression.TruncatedRegressionConfig(
        optimizer="newton", stop=[stopping.DecrementConfig()], newton_steps=2
    )
    assert config.refinement_overlay().stop is None


@pytest.mark.parametrize("optimizer", ["newton", {"name": "newton", "tolerance": 1.0}])
def test_newton_rejects_a_learning_rate_for_the_covariance(optimizer) -> None:
    with pytest.raises(pydantic.ValidationError, match="covariance_matrix_lr"):
        multivariate_normal.TruncatedMultivariateNormalConfig(
            optimizer=optimizer, covariance_matrix_lr=0.1
        )

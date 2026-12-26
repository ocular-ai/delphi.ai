# Author: pstefanou12@
"""Tests for the optimizer sections and the config fields that select them."""

import inspect
from typing import Any, TypeVar
import warnings

import pydantic
import pytest
import torch

from delphi.configs import base, optimizers, schedulers, stopping
from delphi.configs.distributions.truncated import (
    exponential_family,
    multivariate_normal,
)
from delphi.configs.stats.truncated import regression
from delphi.optim import newton
from delphi.optim.lr_scheduler import fisher, inverse_time

TORCH_TARGETS = {
    "sgd": torch.optim.SGD,
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "lbfgs": torch.optim.LBFGS,
}
SCHEDULER_TARGETS = {
    "step": torch.optim.lr_scheduler.StepLR,
    "multi_step": torch.optim.lr_scheduler.MultiStepLR,
    "exponential": torch.optim.lr_scheduler.ExponentialLR,
    "cosine": torch.optim.lr_scheduler.CosineAnnealingLR,
    "linear": torch.optim.lr_scheduler.LinearLR,
    "cyclic": torch.optim.lr_scheduler.CyclicLR,
    "reduce_on_plateau": torch.optim.lr_scheduler.ReduceLROnPlateau,
    "inverse_time": inverse_time.InverseTimeLR,
    "fisher": fisher.FisherLR,
}
Config = exponential_family.WarmStartedExponentialFamilyDistributionConfig


_S = TypeVar("_S", bound=schedulers.SchedulerOptions)


def _scheduler(options: optimizers.OptimizerOptions, cls: type[_S]) -> _S:
    """Return a section's scheduler, checked to be a ``cls``."""
    assert isinstance(options.scheduler, cls)
    return options.scheduler


def test_defaults_resolve_to_the_estimators_sgd() -> None:
    """Nothing set gives the estimator's method, rate and schedule."""
    plain = base.DelphiConfig().options_as(optimizers.SGDOptions)
    assert (plain.name, plain.lr) == ("sgd", 0.1)
    assert plain.scheduler is None
    family = Config()
    main = family.options_as(optimizers.SGDOptions)
    assert main.lr == 0.01
    fisher_options = _scheduler(main, schedulers.FisherLROptions)
    assert fisher_options.refresh_every == 100
    assert not main.model_fields_set
    assert family.optimizer_sections == {"main": main}


def test_a_bare_name_selects_the_method_and_keeps_estimator_defaults() -> None:
    adam = Config(optimizer="Adam").options_as(optimizers.AdamOptions)
    assert (adam.name, adam.lr) == ("adam", 0.01)
    assert isinstance(adam.scheduler, schedulers.FisherLROptions)
    assert adam.model_fields_set == {"name"}


def test_a_section_overrides_estimator_defaults_per_field() -> None:
    config = Config(
        optimizer={
            "name": "sgd",
            "momentum": 0.9,
            "scheduler": {"name": "fisher", "refresh_every": 5},
        }
    )
    sgd = config.options_as(optimizers.SGDOptions)
    assert (sgd.lr, sgd.momentum) == (0.01, 0.9)
    assert _scheduler(sgd, schedulers.FisherLROptions).refresh_every == 5
    assert sgd.model_fields_set == {"name", "momentum", "scheduler"}
    constant = Config(optimizer={"name": "sgd", "scheduler": None})
    assert constant.options_as(optimizers.SGDOptions).scheduler is None
    cosine = Config(optimizer={"name": "sgd", "scheduler": "cosine"})
    cosine_options = cosine.options_as(optimizers.SGDOptions)
    assert cosine_options.scheduler == schedulers.CosineLROptions()


def test_newton_takes_its_method_defaults_over_the_estimators() -> None:
    """No learning rate or schedule, though the estimator sets both."""
    newton_options = Config(optimizer="newton").options_as(optimizers.NewtonOptions)
    assert newton_options.scheduler is None
    assert not hasattr(newton_options, "lr")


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
def test_options_of_another_method_or_out_of_range_fail(optimizer) -> None:
    with pytest.raises(pydantic.ValidationError):
        base.DelphiConfig(optimizer=optimizer)


def test_sections_validate_in_place_of_a_flat_dict() -> None:
    """Newton's options drop their prefix inside the section."""
    newton_options = base.DelphiConfig(
        optimizer={
            "name": "newton",
            "max_iter": 7,
            "ridge": 0.0,
            "tolerance_scale": 1.0,
        }
    ).options_as(optimizers.NewtonOptions)
    assert (newton_options.max_iter, newton_options.ridge) == (7, 0.0)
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
    generator = config.options_as(optimizers.AdamOptions, "generator")
    discriminator = config.options_as(optimizers.AdamOptions, "discriminator")
    assert (generator.lr, discriminator.lr) == (2e-4, 1e-4)
    assert sections["generator"] is not sections["discriminator"]
    with pytest.raises(pydantic.ValidationError, match="not both"):
        base.DelphiConfig(optimizer="sgd", optimizers={"main": "sgd"})
    with pytest.raises(pydantic.ValidationError, match="at least one"):
        base.DelphiConfig(optimizers={})


def test_options_as_checks_the_class_and_the_role() -> None:
    config = base.DelphiConfig(optimizer="adam")
    assert config.options_as(optimizers.AdamOptions).name == "adam"
    assert config.options_as(optimizers.LearningRateOptions).lr == 0.1
    with pytest.raises(TypeError, match="not SGDOptions"):
        config.options_as(optimizers.SGDOptions)
    with pytest.raises(KeyError):
        config.options_as(optimizers.AdamOptions, "other")


def test_unregistered_names_keep_their_extra_keys() -> None:
    custom = base.DelphiConfig(
        optimizer={"name": "mine", "lr": 0.3, "rho": 2}
    ).options_as(optimizers.CustomOptions)
    assert (custom.name, custom.lr, custom.model_dump()["rho"]) == ("mine", 0.3, 2)


def test_old_spellings_translate_with_a_warning() -> None:
    """The flat keywords go through ``model_validate``, as they predate types."""
    with pytest.warns(DeprecationWarning, match="momentum"):
        config = base.DelphiConfig.model_validate(
            {
                "optimizer": "sgd",
                "lr": 0.5,
                "sgd_momentum": 0.9,
                "weight_decay": 0.1,
                "scheduler": "cosine",
                "cosine_eta_min": 0.01,
                "warmup_steps": 3,
                "step_lr_gamma": 0.5,
            }
        )
    assert config.optimizer_sections["main"] == optimizers.SGDOptions(
        lr=0.5,
        momentum=0.9,
        weight_decay=0.1,
        scheduler=schedulers.CosineLROptions(eta_min=0.01, warmup_steps=3),
    )
    with pytest.warns(DeprecationWarning):
        adam = base.DelphiConfig.model_validate(
            {"optimizer": "adam", "betas": (0.8, 0.9), "adam_eps": 1e-6}
        )
    adam_options = adam.options_as(optimizers.AdamOptions)
    assert (adam_options.betas, adam_options.eps) == ((0.8, 0.9), 1e-6)
    with pytest.warns(DeprecationWarning):
        legacy = Config.model_validate(
            {"optimizer": "newton", "newton_ridge": 0.0, "newton_max_draws": 4.0}
        )
    ridge = legacy.options_as(optimizers.NewtonOptions).ridge
    assert (ridge, legacy.max_draws) == (0.0, 4.0)


def test_old_flat_fields_of_another_method_are_dropped() -> None:
    with pytest.warns(DeprecationWarning):
        config = base.DelphiConfig.model_validate(
            {"optimizer": "adam", "sgd_momentum": 0.9, "lr": 0.2}
        )
    assert config.options_as(optimizers.AdamOptions).lr == 0.2


def test_old_scheduler_fields_follow_the_estimators_scheduler() -> None:
    """``fisher_refresh_every`` alone edits the default Fisher schedule."""
    with pytest.warns(DeprecationWarning):
        config = Config.model_validate({"fisher_refresh_every": 7, "constant": False})
    fisher_options = _scheduler(
        config.options_as(optimizers.SGDOptions), schedulers.FisherLROptions
    )
    assert fisher_options.refresh_every == 7
    for legacy in ({"constant": True}, {"scheduler": None}):
        with pytest.warns(DeprecationWarning):
            held = Config.model_validate(legacy)
        assert held.options_as(optimizers.SGDOptions).scheduler is None


def test_old_spellings_beside_a_section_are_ambiguous() -> None:
    with pytest.raises(pydantic.ValidationError, match="inside the optimizer"):
        base.DelphiConfig.model_validate({"optimizer": {"name": "sgd"}, "lr": 0.1})
    with pytest.raises(pydantic.ValidationError, match="inside the optimizer"):
        base.DelphiConfig.model_validate({"optimizers": {"main": "sgd"}, "lr": 0.1})


def test_new_spellings_do_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Config(optimizer={"name": "newton", "ridge": 0.0}, max_draws=3.0)
        Config(optimizer="adam")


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
    first_options = first.options_as(optimizers.SGDOptions)
    first_options.lr = 5.0
    _scheduler(first_options, schedulers.CosineLROptions).eta_min = 1.0
    assert given == snapshot
    assert Config.model_validate(given).options_as(optimizers.SGDOptions).lr == 0.01
    copy = first.model_copy()
    copy.options_as(optimizers.SGDOptions).lr = 9.0
    assert first_options.lr == 5.0
    legacy = {"optimizer": "adam", "lr": 0.3}
    with pytest.warns(DeprecationWarning):
        Config.model_validate(legacy)
    assert legacy == {"optimizer": "adam", "lr": 0.3}


def test_newton_resolution_keeps_explicit_budgets() -> None:
    resolved = Config(optimizer={"name": "newton", "max_iter": 12}).training_config()
    assert (resolved.batch_size, resolved.iterations) == (-1, 12)
    assert resolved.epochs is None
    explicit = Config(optimizer="newton", iterations=4, batch_size=8).training_config()
    assert (explicit.batch_size, explicit.iterations) == (8, 4)


def test_estimator_defaults_follow_the_method_that_owns_them() -> None:
    """Regression's Fisher schedule belongs to SGD, not to Adam."""
    sgd = regression.TruncatedRegressionConfig().options_as(optimizers.SGDOptions)
    assert isinstance(sgd.scheduler, schedulers.FisherLROptions)
    adam = regression.TruncatedRegressionConfig(optimizer="adam")
    assert adam.options_as(optimizers.AdamOptions).scheduler is None
    lds = regression.TruncatedLinearDynamicalSystemConfig()
    assert lds.options_as(optimizers.OptimizerOptions).scheduler is None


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
    kwargs = optimizers.NewtonOptions().kwargs()
    assert set(kwargs) == {"damping_threshold", "max_backtracks", "ridge"}
    assert set(kwargs) <= set(inspect.signature(newton.Newton).parameters)


@pytest.mark.parametrize("name", sorted(SCHEDULER_TARGETS))
def test_scheduler_kwargs_are_parameters_of_the_torch_class(name) -> None:
    target = SCHEDULER_TARGETS[name]
    emitted = set(schedulers.SCHEMAS[name].model_validate({"name": name}).kwargs())
    # FisherLR reads its curvature through a callable and takes the rest.
    assert emitted <= set(inspect.signature(target).parameters)


def test_legacy_keys_cover_every_old_field_and_no_estimator_field() -> None:
    assert {"lr", "sgd_momentum", "newton_ridge", "fisher_mu", "step_lr_gamma"} <= (
        optimizers.LEGACY_KEYS
    )
    assert not optimizers.LEGACY_KEYS & set(base.DelphiConfig.model_fields)
    assert not optimizers.LEGACY_KEYS & {"newton_steps", "newton_damped"}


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
        optimizer="newton", stop=[stopping.DecrementSpec()], newton_steps=2
    )
    assert config.refinement_overlay().stop is None


@pytest.mark.parametrize("optimizer", ["newton", {"name": "newton", "tolerance": 1.0}])
def test_newton_rejects_a_learning_rate_for_the_covariance(optimizer) -> None:
    with pytest.raises(pydantic.ValidationError, match="covariance_matrix_lr"):
        multivariate_normal.TruncatedMultivariateNormalConfig(
            optimizer=optimizer, covariance_matrix_lr=0.1
        )

# Author: pstefanou12@
"""Tests for the optimizer sections and the config fields that select them."""

import inspect
import warnings

import pydantic
import pytest
import torch

from delphi.configs import base, optimizers, schedulers
from delphi.configs.distributions.truncated import exponential_family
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


def test_defaults_resolve_to_the_estimators_sgd() -> None:
    """Nothing set gives the estimator's method, rate and schedule."""
    plain = base.DelphiConfig()
    assert (plain.optimizer.name, plain.optimizer.lr) == ("sgd", 0.1)
    assert plain.optimizer.scheduler is None
    family = Config()
    assert family.optimizer.lr == 0.01
    assert family.optimizer.scheduler.name == "fisher"
    assert family.optimizer.scheduler.refresh_every == 100
    assert not family.optimizer.model_fields_set
    assert family.optimizer_sections == {"main": family.optimizer}


def test_a_bare_name_selects_the_method_and_keeps_estimator_defaults() -> None:
    adam = Config(optimizer="Adam")
    assert (adam.optimizer.name, adam.optimizer.lr) == ("adam", 0.01)
    assert adam.optimizer.scheduler.name == "fisher"
    assert adam.optimizer.model_fields_set == {"name"}


def test_a_section_overrides_estimator_defaults_per_field() -> None:
    config = Config(
        optimizer={
            "name": "sgd",
            "momentum": 0.9,
            "scheduler": {"name": "fisher", "refresh_every": 5},
        }
    )
    assert (config.optimizer.lr, config.optimizer.momentum) == (0.01, 0.9)
    assert config.optimizer.scheduler.refresh_every == 5
    assert config.optimizer.model_fields_set == {"name", "momentum", "scheduler"}
    assert (
        Config(optimizer={"name": "sgd", "scheduler": None}).optimizer.scheduler is None
    )
    cosine = Config(optimizer={"name": "sgd", "scheduler": "cosine"})
    assert cosine.optimizer.scheduler == schedulers.CosineLROptions()


def test_newton_takes_its_method_defaults_over_the_estimators() -> None:
    """No learning rate or schedule, though the estimator sets both."""
    newton_options = Config(optimizer="newton").optimizer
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
    ).optimizer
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
    assert (sections["generator"].lr, sections["discriminator"].lr) == (2e-4, 1e-4)
    assert sections["generator"] is not sections["discriminator"]
    with pytest.raises(pydantic.ValidationError, match="not both"):
        base.DelphiConfig(optimizer="sgd", optimizers={"main": "sgd"})
    with pytest.raises(pydantic.ValidationError, match="at least one"):
        base.DelphiConfig(optimizers={})


def test_unregistered_names_keep_their_extra_keys() -> None:
    custom = base.DelphiConfig(
        optimizer={"name": "mine", "lr": 0.3, "rho": 2}
    ).optimizer
    assert (custom.name, custom.lr, custom.rho) == ("mine", 0.3, 2)


def test_old_spellings_translate_with_a_warning() -> None:
    with pytest.warns(DeprecationWarning, match="momentum"):
        config = base.DelphiConfig(
            optimizer="sgd",
            lr=0.5,
            sgd_momentum=0.9,
            weight_decay=0.1,
            scheduler="cosine",
            cosine_eta_min=0.01,
            warmup_steps=3,
            step_lr_gamma=0.5,
        )
    assert config.optimizer == optimizers.SGDOptions(
        lr=0.5,
        momentum=0.9,
        weight_decay=0.1,
        scheduler=schedulers.CosineLROptions(eta_min=0.01, warmup_steps=3),
    )
    with pytest.warns(DeprecationWarning):
        adam = base.DelphiConfig(optimizer="adam", betas=(0.8, 0.9), adam_eps=1e-6)
    assert (adam.optimizer.betas, adam.optimizer.eps) == ((0.8, 0.9), 1e-6)
    with pytest.warns(DeprecationWarning):
        legacy = Config(optimizer="newton", newton_ridge=0.0, newton_max_draws=4.0)
    assert (legacy.optimizer.ridge, legacy.max_draws) == (0.0, 4.0)


def test_old_flat_fields_of_another_method_are_dropped() -> None:
    with pytest.warns(DeprecationWarning):
        config = base.DelphiConfig(optimizer="adam", sgd_momentum=0.9, lr=0.2)
    assert config.optimizer.lr == 0.2


def test_old_scheduler_fields_follow_the_estimators_scheduler() -> None:
    """``fisher_refresh_every`` alone edits the default Fisher schedule."""
    with pytest.warns(DeprecationWarning):
        config = Config(fisher_refresh_every=7, constant=False)
    assert config.optimizer.scheduler.refresh_every == 7
    with pytest.warns(DeprecationWarning):
        assert Config(constant=True).optimizer.scheduler is None
    with pytest.warns(DeprecationWarning):
        assert Config(scheduler=None).optimizer.scheduler is None


def test_old_spellings_beside_a_section_are_ambiguous() -> None:
    with pytest.raises(pydantic.ValidationError, match="inside the optimizer"):
        base.DelphiConfig(optimizer={"name": "sgd"}, lr=0.1)
    with pytest.raises(pydantic.ValidationError, match="inside the optimizer"):
        base.DelphiConfig(optimizers={"main": "sgd"}, lr=0.1)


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
    given = {"optimizer": {"name": "sgd", "scheduler": "cosine"}, "epochs": 3}
    snapshot = {"optimizer": {"name": "sgd", "scheduler": "cosine"}, "epochs": 3}
    first = Config(**given)
    first.optimizer.lr = 5.0
    first.optimizer.scheduler.eta_min = 1.0
    assert given == snapshot
    assert Config(**given).optimizer.lr == 0.01
    copy = first.model_copy()
    copy.optimizer.lr = 9.0
    assert first.optimizer.lr == 5.0
    legacy = {"optimizer": "adam", "lr": 0.3}
    with pytest.warns(DeprecationWarning):
        Config(**legacy)
    assert legacy == {"optimizer": "adam", "lr": 0.3}


def test_newton_resolution_keeps_explicit_budgets() -> None:
    resolved = Config(optimizer={"name": "newton", "max_iter": 12}).training_config()
    assert (resolved.batch_size, resolved.iterations) == (-1, 12)
    assert resolved.epochs is None
    explicit = Config(optimizer="newton", iterations=4, batch_size=8).training_config()
    assert (explicit.batch_size, explicit.iterations) == (8, 4)


def test_estimator_defaults_follow_the_method_that_owns_them() -> None:
    """Regression's Fisher schedule belongs to SGD, not to Adam."""
    assert regression.TruncatedRegressionConfig().optimizer.scheduler.name == "fisher"
    adam = regression.TruncatedRegressionConfig(optimizer="adam")
    assert adam.optimizer.scheduler is None
    lds = regression.TruncatedLinearDynamicalSystemConfig()
    assert lds.optimizer.scheduler is None


def test_resolved_config_round_trips_through_a_dump() -> None:
    config = Config(optimizer={"name": "adam", "lr": 0.3}, epochs=2)
    again = Config(**config.model_dump(exclude_unset=True))
    assert again.optimizer == config.optimizer


@pytest.mark.parametrize("name", sorted(TORCH_TARGETS))
def test_kwargs_are_parameters_of_the_torch_class(name) -> None:
    target = TORCH_TARGETS[name]
    emitted = set(optimizers.SCHEMAS[name]().kwargs())
    assert emitted <= set(inspect.signature(target).parameters)


def test_newton_kwargs_are_its_own_arguments() -> None:
    kwargs = optimizers.NewtonOptions().kwargs()
    assert set(kwargs) == {"damping_threshold", "ridge"}
    assert set(kwargs) <= set(inspect.signature(newton.Newton).parameters)


@pytest.mark.parametrize("name", sorted(SCHEDULER_TARGETS))
def test_scheduler_kwargs_are_parameters_of_the_torch_class(name) -> None:
    target = SCHEDULER_TARGETS[name]
    emitted = set(schedulers.SCHEMAS[name]().kwargs())
    # FisherLR reads its curvature through a callable and takes the rest.
    assert emitted <= set(inspect.signature(target).parameters)


def test_legacy_keys_cover_every_old_field_and_no_estimator_field() -> None:
    assert {"lr", "sgd_momentum", "newton_ridge", "fisher_mu", "step_lr_gamma"} <= (
        optimizers.LEGACY_KEYS
    )
    assert not optimizers.LEGACY_KEYS & set(base.DelphiConfig.model_fields)
    assert not optimizers.LEGACY_KEYS & {"newton_steps", "newton_damped"}

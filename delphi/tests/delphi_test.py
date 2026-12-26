# Author: pstefanou12@
"""Tests for optimizer and scheduler construction in delphi.delphi."""

from typing import Literal

import pydantic
import pytest
import torch

from delphi import delphi
from delphi.algorithms import plan
from delphi.base import errors
from delphi.configs import base, optimizers
from delphi.configs.stats import linear
from delphi.configs.stats.truncated import regression
from delphi.optim import newton
from delphi.optim.lr_scheduler import fisher
from delphi.utils import constants


class Model(delphi.DelphiModel[regression.TruncatedRegressionConfig]):
    """Minimal concrete model with a parameter to optimize."""

    defaults = regression.TruncatedRegressionConfig

    def __init__(self, hyperparameters: base.Hyperparameters):
        super().__init__(hyperparameters=hyperparameters)
        self.linear = torch.nn.Linear(2, 1)


class SiblingModel(delphi.DelphiModel[regression.TruncatedRegressionConfig]):
    """A sibling of Model, deriving from DelphiModel independently.

    Separate from Model rather than a child of it, because inheriting a
    parent's registrations is correct; what must not happen is one model
    seeing another's.
    """

    defaults = regression.TruncatedRegressionConfig

    def __init__(self, hyperparameters: base.Hyperparameters):
        super().__init__(hyperparameters=hyperparameters)
        self.linear = torch.nn.Linear(2, 1)


def test_builtin_optimizers_build_from_their_sections() -> None:
    """Each built-in is constructed without needing a registered factory."""
    targets: dict[str, type[torch.optim.Optimizer]] = {
        "sgd": torch.optim.SGD,
        "adam": torch.optim.Adam,
        "adamw": torch.optim.AdamW,
        "lbfgs": torch.optim.LBFGS,
    }
    for name, target in targets.items():
        optimizer, schedule = Model(
            {"optimizer": {"name": name, "lr": 0.05, "scheduler": None}}
        ).make_optimizer_and_schedule()
        assert isinstance(optimizer, target)
        assert schedule is None
        assert optimizer is not None
        assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)


def test_every_scheduler_builds() -> None:
    """Each scheduler is constructed from its section."""
    for name, (target, _) in delphi.SCHEDULER_SECTIONS.items():
        scheduler: dict = {"name": name.value}
        if name is constants.SchedulerType.FISHER:
            # Model declares no hessian(), which is the path a caller takes
            # when supplying the curvature constants directly.
            scheduler |= {"mu": 0.5, "smoothness": 8.0}
        hyperparameters: dict = {
            "optimizer": {"name": "sgd", "scheduler": scheduler},
            "epochs": 5,
        }
        _, schedule = Model(hyperparameters).make_optimizer_and_schedule()
        assert isinstance(schedule, target)


def test_fisher_scheduler_refuses_a_model_without_a_hessian() -> None:
    """Deriving the spectrum needs a Hessian, so say so rather than guess."""
    with pytest.raises(NotImplementedError, match="hessian"):
        Model(
            {"optimizer": {"name": "sgd", "scheduler": "fisher"}, "epochs": 5}
        ).make_optimizer_and_schedule()


def test_fisher_scheduler_derives_its_constants_from_a_hessian() -> None:
    """A model that reports curvature needs no learning rate of its own."""

    class CurvedModel(Model):  # pylint: disable=too-few-public-methods
        """Model whose Hessian has a known spectrum."""

        independent_coordinates = True

        def hessian(self) -> torch.Tensor:
            """Return a diagonal Hessian with eigenvalues 2 and 50."""
            return torch.diag(torch.tensor([2.0, 50.0]))

    _, schedule = CurvedModel(
        {"optimizer": {"name": "sgd", "scheduler": "fisher"}, "epochs": 5}
    ).make_optimizer_and_schedule()
    assert isinstance(schedule, fisher.FisherLR)
    assert (schedule.mu, schedule.smoothness) == (2.0, 50.0)
    # Starts at 1 / smoothness, the largest step that stays stable.
    assert schedule.get_last_lr()[0] == pytest.approx(1.0 / 50.0)


def test_global_registration_reaches_models_defined_earlier() -> None:
    """A factory registered on DelphiModel works for pre-existing subclasses.

    This is the notebook case: the estimators are defined at import time and
    the user registers afterwards. Resolving along the MRO rather than copying
    at class-definition time is what makes it work.
    """
    delphi.DelphiModel.register_optimizer(
        "late_probe", lambda model, params: torch.optim.RMSprop(params, lr=0.3)
    )
    optimizer, _ = Model(
        {"optimizer": {"name": "late_probe", "scheduler": None}}
    ).make_optimizer_and_schedule()
    assert isinstance(optimizer, torch.optim.RMSprop)


def test_registration_does_not_leak_to_siblings_or_the_base() -> None:
    """One model's factory stays its own; a child still inherits it."""

    def factory(model, params):  # pylint: disable=unused-argument
        return torch.optim.RMSprop(params, lr=0.1)

    class Child(Model):
        """Inherits Model's registrations, which is intended."""

    Model.register_optimizer("isolated_probe", factory)
    probe = {"optimizer": {"name": "sgd", "scheduler": None}}
    assert Model(probe)._optimizer_entry("isolated_probe").factory is factory  # pylint: disable=protected-access
    assert Child(probe)._optimizer_entry("isolated_probe").factory is factory  # pylint: disable=protected-access
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        SiblingModel(probe)._optimizer_entry("isolated_probe")  # pylint: disable=protected-access
    assert "isolated_probe" not in delphi.DelphiModel.__dict__.get(
        "_OPTIMIZER_REGISTRY", {}
    )


def test_registered_factory_overrides_a_builtin_for_that_model_only() -> None:
    """A custom factory wins, and the override does not escape the subclass."""

    class Overriding(Model):
        """Replaces SGD for itself alone."""

    Overriding.register_optimizer(
        "sgd", lambda model, params: torch.optim.RMSprop(params, lr=0.9)
    )
    overridden, _ = Overriding(
        {"optimizer": {"name": "sgd", "scheduler": None}}
    ).make_optimizer_and_schedule()
    untouched, _ = Model(
        {"optimizer": {"name": "sgd", "scheduler": None}}
    ).make_optimizer_and_schedule()
    assert isinstance(overridden, torch.optim.RMSprop)
    assert isinstance(untouched, torch.optim.SGD)


def test_unknown_optimizer_raises() -> None:
    """A name that is neither registered nor built in is rejected."""
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        Model(
            {"optimizer": {"name": "not_an_optimizer", "scheduler": None}}
        ).make_optimizer_and_schedule()


def test_unknown_scheduler_raises() -> None:
    """A scheduler name outside SchedulerType is rejected."""
    with pytest.raises(ValueError, match="Unsupported scheduler"):
        Model(
            {"optimizer": {"name": "sgd", "scheduler": "not_a_scheduler"}}
        ).make_optimizer_and_schedule()


def test_a_config_instance_configures_like_its_dict() -> None:
    """The model holds a copy, so its edits never reach the caller's."""
    given = regression.TruncatedRegressionConfig(
        optimizer={"name": "sgd", "lr": 0.5}, epochs=3
    )
    model = Model(given)
    same = Model({"optimizer": {"name": "sgd", "lr": 0.5}, "epochs": 3})
    assert model.hp == same.hp
    model.hp.options_as(optimizers.SGDOptions).lr = 0.1
    assert given.options_as(optimizers.SGDOptions).lr == 0.5


def test_a_config_of_another_model_raises() -> None:
    """A config the model's defaults cannot take is not guessed at."""
    with pytest.raises(
        errors.InvalidArgumentTypeError, match="TruncatedRegressionConfig"
    ):
        Model(linear.LassoConfig())


def test_newton_refuses_a_model_without_a_hessian() -> None:
    with pytest.raises(errors.InvalidArgumentValueError, match="hessian"):
        Model({"optimizer": "newton"}).make_optimizer_and_schedule()


class CurvedModel(Model):
    """Model whose Hessian is twice the identity, as Newton needs."""

    def hessian(self, theta: torch.Tensor) -> torch.Tensor:
        """Return twice the identity, sized to theta."""
        return 2.0 * torch.eye(theta.numel())

    def decrement_tolerance(self) -> float:
        """Return a fixed tolerance."""
        return 0.5


def test_newton_reads_the_model_curvature() -> None:
    optimizer, _ = CurvedModel({"optimizer": "newton"}).make_optimizer_and_schedule()
    assert isinstance(optimizer, newton.Newton)
    assert optimizer.hessian(torch.zeros(3)).shape == (3, 3)


def test_newton_training_defaults_fill_only_unset_fields() -> None:
    given = {"optimizer": {"name": "newton", "max_iter": 12}, "iterations": 7}
    hyperparameters = Model(given).hp
    assert hyperparameters.batch_size == -1
    assert hyperparameters.optimizer_sections["main"].scheduler is None
    assert hyperparameters.iterations == 7
    assert "batch_size" not in hyperparameters.model_fields_set
    assert Model({"optimizer": "newton"}).hp.iterations == 30


def test_newton_training_defaults_leave_the_callers_config_alone() -> None:
    given = regression.TruncatedRegressionConfig(optimizer="newton")
    Model(given)
    assert given.batch_size != -1


def test_sgd_keeps_the_model_defaults() -> None:
    default = regression.TruncatedRegressionConfig()
    assert Model({}).hp.batch_size == default.batch_size


class Scalars(delphi.DelphiModel[base.DelphiConfig]):
    """Two disjoint scalar parameters, as a two-network model has."""

    defaults = base.DelphiConfig

    def __init__(self, hyperparameters: base.Hyperparameters = None):
        super().__init__(hyperparameters=hyperparameters)
        self.first = torch.nn.Parameter(torch.zeros(1))
        self.second = torch.nn.Parameter(torch.zeros(1))

    def parameter_groups_for(self, role: str) -> list[dict]:
        """Give each named role its own scalar, and main both."""
        if role == "main":
            return self.parameter_groups()
        return [{"params": [{"first": self.first, "second": self.second}[role]]}]


def test_one_method_under_two_roles_builds_independent_optimizers() -> None:
    model = Scalars(
        {
            "optimizers": {
                "first": {"name": "adam", "lr": 0.2},
                "second": {"name": "adam", "lr": 0.7},
            }
        }
    )
    optimizer, schedule = model.make_optimizer_and_schedule()
    assert (optimizer, schedule) == (None, None)
    assert sorted(model.optimizers) == ["first", "second"]
    first, second = model.optimizers["first"], model.optimizers["second"]
    assert first is not second
    assert first.param_groups[0]["lr"] == 0.2
    assert second.param_groups[0]["lr"] == 0.7
    assert first.param_groups[0]["params"] == [model.first]
    assert second.param_groups[0]["params"] == [model.second]
    model.validate_before_training()


def test_roles_get_their_own_schedulers() -> None:
    model = Scalars(
        {
            "optimizers": {
                "first": {"name": "sgd", "scheduler": {"name": "step", "step_size": 1}},
                "second": {"name": "sgd", "scheduler": None},
            }
        }
    )
    model.make_optimizer_and_schedule()
    assert isinstance(model.schedules["first"], torch.optim.lr_scheduler.StepLR)
    assert model.schedules["second"] is None
    assert model.schedules["first"].optimizer is model.optimizers["first"]


def test_several_roles_need_parameters_assigned_to_them() -> None:
    with pytest.raises(errors.InvalidArgumentValueError, match="parameter_groups_for"):
        Model({"optimizers": {"a": "sgd", "b": "sgd"}}).make_optimizer_and_schedule()


def test_a_single_optimizer_is_the_main_role() -> None:
    model = Scalars({"optimizer": {"name": "sgd", "lr": 0.3}})
    optimizer, _ = model.make_optimizer_and_schedule()
    assert model.optimizers == {"main": optimizer} and model.optimizer is optimizer


class Gan(Scalars):
    """Builds its own optimizers, as the plan's example does."""

    def configure_optimizers(self):
        return {
            "generator": torch.optim.Adam([self.first], lr=2e-4),
            "discriminator": torch.optim.Adam([self.second], lr=1e-4),
        }


def test_configure_optimizers_may_return_a_mapping() -> None:
    model = Gan()
    assert model.make_optimizer_and_schedule() == (None, None)
    assert sorted(model.optimizers) == ["discriminator", "generator"]
    model.validate_before_training()


def test_configure_optimizers_may_return_one_optimizer_or_none() -> None:
    class One(Scalars):
        """A single optimizer of its own."""

        def configure_optimizers(self):
            return torch.optim.SGD([self.first], lr=0.5)

    class Solver(Scalars):
        """A solver that owns its updates."""

        def configure_optimizers(self):
            return None

    one = One()
    optimizer, _ = one.make_optimizer_and_schedule()
    assert optimizer is one.optimizer is one.optimizers["main"]
    solver = Solver()
    assert solver.make_optimizer_and_schedule() == (None, None)
    assert solver.optimizers == {}
    with pytest.raises(RuntimeError, match="no optimizer"):
        solver.validate_before_training()


def test_an_override_rejects_configured_optimizers_it_never_reads() -> None:
    with pytest.raises(ValueError, match="ignores the configured optimizers"):
        Gan({"optimizer": {"name": "adam", "lr": 0.1}}).make_optimizer_and_schedule()
    with pytest.raises(ValueError, match="generator"):
        Gan({"optimizers": {"generator": "adam"}}).make_optimizer_and_schedule()


def test_an_override_may_read_its_options_from_the_config() -> None:
    class Tuned(Scalars):
        """Reads its learning rate from the config."""

        def configure_optimizers(self):
            options = self.optimizer_options()
            return torch.optim.SGD([self.first], lr=options.lr)

    model = Tuned({"optimizer": {"name": "sgd", "lr": 0.25}})
    optimizer, _ = model.make_optimizer_and_schedule()
    assert optimizer is not None
    assert optimizer.param_groups[0]["lr"] == 0.25
    with pytest.raises(errors.InvalidArgumentValueError, match="no 'other'"):
        model.optimizer_options("other")


class RMSpropOptions(optimizers.OptimizerOptions):
    """Options of the registered RMSprop."""

    name: Literal["rms"] = "rms"
    lr: float = 0.01
    alpha: float = pydantic.Field(default=0.9, gt=0.0)


def test_a_registered_factory_receives_its_validated_options() -> None:
    class Registered(Scalars):
        """Owns its registration."""

    Registered.register_optimizer(
        "rms",
        lambda model, params, options: torch.optim.RMSprop(
            params, lr=options.lr, alpha=options.alpha
        ),
        schema=RMSpropOptions,
        stop=("gradient_norm",),
    )
    model = Registered(
        {
            "optimizers": {
                "first": {"name": "rms", "alpha": 0.5},
                "second": {"name": "sgd"},
            }
        }
    )
    model.make_optimizer_and_schedule()
    first = model.optimizers["first"]
    assert isinstance(first, torch.optim.RMSprop)
    assert (first.param_groups[0]["alpha"], first.param_groups[0]["lr"]) == (0.5, 0.01)
    assert first.param_groups[0]["params"] == [model.first]
    assert isinstance(model.optimizers["second"], torch.optim.SGD)
    assert model._optimizer_entry("rms").stop == ("gradient_norm",)  # pylint: disable=protected-access
    with pytest.raises(pydantic.ValidationError, match="alpha"):
        Registered({"optimizer": {"name": "rms", "alpha": -1.0}})
    assert delphi.OPTIMIZERS["newton"].stop == ("decrement",)
    assert delphi.OPTIMIZERS["sgd"].stop == ("gradient_norm",)
    assert delphi.OPTIMIZERS["lbfgs"].stop == ("loss_change",)


def test_building_optimizers_leaves_the_config_and_later_fits_unchanged() -> None:
    given = {"optimizer": {"name": "sgd", "scheduler": "cosine"}, "epochs": 3}
    before = {"optimizer": {"name": "sgd", "scheduler": "cosine"}, "epochs": 3}
    first = Scalars(given)
    first.make_optimizer_and_schedule()
    first.hp.options_as(optimizers.SGDOptions).lr = 9.0
    second = Scalars(given)
    optimizer, _ = second.make_optimizer_and_schedule()
    assert optimizer is not None
    assert given == before
    assert optimizer.param_groups[0]["lr"] == 0.1
    swapped = Scalars({"optimizer": "adam", "epochs": 3})
    assert isinstance(swapped.make_optimizer_and_schedule()[0], torch.optim.Adam)
    assert isinstance(Scalars(given).make_optimizer_and_schedule()[0], torch.optim.SGD)


class LayeredConfig(base.DelphiConfig):
    """An estimator with its own default rate and schedule."""

    optimizer_defaults = {"*": {"lr": 0.3, "scheduler": {"name": "cosine"}}}


def test_a_registered_schema_keeps_estimator_defaults_in_any_config() -> None:
    """The model's own config and a procedure's override resolve alike."""

    class Registered(Scalars):
        """Owns its registration."""

        defaults = LayeredConfig

    Registered.register_optimizer(
        "rms",
        lambda model, params, options: torch.optim.RMSprop(params, lr=options.lr),
        schema=RMSpropOptions,
    )
    given = {"optimizer": {"name": "rms", "alpha": 0.5}, "iterations": 3}
    model = Registered(given)
    override = plan.TrainingPlan(model, config=LayeredConfig.model_validate(given)).main
    for config in (model.hp, override):
        options = config.options_as(RMSpropOptions)
        assert (options.lr, options.alpha) == (0.3, 0.5)
        assert options.scheduler is not None and options.scheduler.name == "cosine"
        assert options.model_fields_set == {"name", "alpha"}

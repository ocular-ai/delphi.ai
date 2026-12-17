# Author: pstefanou12@
"""Tests for optimizer and scheduler construction in delphi.delphi."""

import inspect

import pydantic
import pytest
import torch

from delphi.base import errors
from delphi.configs import base
from delphi.configs.stats import linear
from delphi.configs.stats.truncated import regression
import delphi.delphi
from delphi.delphi import DelphiModel
from delphi.optim import convergence, newton
from delphi.optim.lr_scheduler import fisher
from delphi.utils import constants


class Model(DelphiModel[regression.TruncatedRegressionConfig]):
    """Minimal concrete model with a parameter to optimize."""

    defaults = regression.TruncatedRegressionConfig

    def __init__(self, hyperparameters: base.Hyperparameters):
        super().__init__(hyperparameters=hyperparameters)
        self.linear = torch.nn.Linear(2, 1)


class SiblingModel(DelphiModel[regression.TruncatedRegressionConfig]):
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
    for name, (target, _) in delphi.delphi.OPTIMIZER_SECTIONS.items():
        if name == constants.OptimizerType.NEWTON:
            # Built from the model's curvature, which Model lacks; see below.
            continue
        optimizer, _ = Model(
            {"optimizer": name, "lr": 0.05, "constant": True}
        ).make_optimizer_and_schedule()
        assert isinstance(optimizer, target)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)


def test_every_scheduler_builds() -> None:
    """Each scheduler is constructed from its section."""
    for name, (target, _) in delphi.delphi.SCHEDULER_SECTIONS.items():
        hyperparameters: dict = {
            "scheduler": name.value,
            "epochs": 5,
            "constant": False,
        }
        if name is constants.SchedulerType.FISHER:
            # Model declares no hessian(), which is the path a caller takes
            # when supplying the curvature constants directly.
            hyperparameters |= {"fisher_mu": 0.5, "fisher_smoothness": 8.0}
        _, schedule = Model(hyperparameters).make_optimizer_and_schedule()
        assert isinstance(schedule, target)


def test_fisher_scheduler_refuses_a_model_without_a_hessian() -> None:
    """Deriving the spectrum needs a Hessian, so say so rather than guess."""
    with pytest.raises(NotImplementedError, match="hessian"):
        Model(
            {"scheduler": "fisher", "epochs": 5, "constant": False}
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
        {"scheduler": "fisher", "epochs": 5, "constant": False}
    ).make_optimizer_and_schedule()
    assert isinstance(schedule, fisher.FisherLR)
    assert (schedule.mu, schedule.smoothness) == (2.0, 50.0)
    # Starts at 1 / smoothness, the largest step that stays stable.
    assert schedule.get_last_lr()[0] == pytest.approx(1.0 / 50.0)


def test_section_aliases_match_their_torch_signature() -> None:
    """Every name a section emits is a real parameter of its torch class."""
    for target, section in list(delphi.delphi.OPTIMIZER_SECTIONS.values()) + list(
        delphi.delphi.SCHEDULER_SECTIONS.values()
    ):
        accepted = set(inspect.signature(target).parameters)
        # A field without an alias is read by the model, not passed on.
        emitted = {
            field.serialization_alias
            for field in section.model_fields.values()
            if field.serialization_alias
        }
        assert emitted <= accepted, f"{sorted(emitted - accepted)} not on {target}"


def test_global_registration_reaches_models_defined_earlier() -> None:
    """A factory registered on DelphiModel works for pre-existing subclasses.

    This is the notebook case: the estimators are defined at import time and
    the user registers afterwards. Resolving along the MRO rather than copying
    at class-definition time is what makes it work.
    """
    DelphiModel.register_optimizer(
        "late_probe", lambda model, params: torch.optim.RMSprop(params, lr=0.3)
    )
    optimizer, _ = Model(
        {"optimizer": "late_probe", "constant": True}
    ).make_optimizer_and_schedule()
    assert isinstance(optimizer, torch.optim.RMSprop)


def test_multi_optimizer_models_bypass_the_registry() -> None:
    """A GAN-style model builds its own optimizers and still validates."""

    class Gan(Model):
        """Two optimizers stepped from train_batch, as a GAN needs."""

        def make_optimizer_and_schedule(self, checkpoint=None):
            self.optimizers = {
                "generator": torch.optim.Adam(self.linear.parameters(), lr=1e-3),
                "discriminator": torch.optim.Adam(self.linear.parameters(), lr=4e-4),
            }
            return None, None

    model = Gan({"constant": True})
    model.make_optimizer_and_schedule()
    model.validate_before_training()
    assert sorted(model.optimizers) == ["discriminator", "generator"]


def test_registration_does_not_leak_to_siblings_or_the_base() -> None:
    """One model's factory stays its own; a child still inherits it."""

    def factory(model, params):  # pylint: disable=unused-argument
        return torch.optim.RMSprop(params, lr=0.1)

    class Child(Model):
        """Inherits Model's registrations, which is intended."""

    Model.register_optimizer("isolated_probe", factory)
    probe = {"optimizer": "sgd", "constant": True}
    assert Model(probe)._registered_factory("isolated_probe") is factory  # pylint: disable=protected-access
    assert Child(probe)._registered_factory("isolated_probe") is factory  # pylint: disable=protected-access
    assert SiblingModel(probe)._registered_factory("isolated_probe") is None  # pylint: disable=protected-access
    assert "isolated_probe" not in DelphiModel.__dict__.get("_OPTIMIZER_REGISTRY", {})


def test_registered_factory_overrides_a_builtin_for_that_model_only() -> None:
    """A custom factory wins, and the override does not escape the subclass."""

    class Overriding(Model):
        """Replaces SGD for itself alone."""

    Overriding.register_optimizer(
        "sgd", lambda model, params: torch.optim.RMSprop(params, lr=0.9)
    )
    overridden, _ = Overriding(
        {"optimizer": "sgd", "constant": True}
    ).make_optimizer_and_schedule()
    untouched, _ = Model(
        {"optimizer": "sgd", "constant": True}
    ).make_optimizer_and_schedule()
    assert isinstance(overridden, torch.optim.RMSprop)
    assert isinstance(untouched, torch.optim.SGD)


def test_unknown_optimizer_raises() -> None:
    """A name that is neither registered nor built in is rejected."""
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        Model(
            {"optimizer": "not_an_optimizer", "constant": True}
        ).make_optimizer_and_schedule()


def test_unknown_scheduler_raises() -> None:
    """A scheduler name outside SchedulerType is rejected."""
    with pytest.raises(ValueError, match="Unsupported scheduler"):
        Model(
            {"scheduler": "not_a_scheduler", "constant": False}
        ).make_optimizer_and_schedule()


def test_sections_are_module_level_not_model_state() -> None:
    """The lookup tables are constants, not attributes of the model."""
    assert not hasattr(DelphiModel, "_OPTIMIZER_SECTIONS")
    assert not hasattr(DelphiModel, "_SCHEDULER_SECTIONS")
    assert isinstance(delphi.delphi.OPTIMIZER_SECTIONS, dict)
    assert all(
        issubclass(section, pydantic.BaseModel)
        for _, section in delphi.delphi.OPTIMIZER_SECTIONS.values()
    )


def test_a_config_instance_configures_like_its_dict() -> None:
    """The model holds a copy, so its edits never reach the caller's."""
    given = regression.TruncatedRegressionConfig(lr=0.5, epochs=3)
    model = Model(given)
    assert model.hyperparameters == Model({"lr": 0.5, "epochs": 3}).hyperparameters
    model.hyperparameters.lr = 0.1
    assert given.lr == 0.5


def test_a_config_of_another_model_raises() -> None:
    """A config the model's defaults cannot take is not guessed at."""
    with pytest.raises(
        errors.InvalidArgumentTypeError, match="TruncatedRegressionConfig"
    ):
        Model(linear.LassoConfig())


def test_newton_refuses_a_model_without_a_hessian() -> None:
    with pytest.raises(errors.InvalidArgumentValueError, match="hessian"):
        Model({"optimizer": "newton", "constant": True}).make_optimizer_and_schedule()


class CurvedModel(Model):
    """Model whose Hessian is twice the identity, as Newton needs."""

    def hessian(self, theta: torch.Tensor) -> torch.Tensor:
        """Return twice the identity, sized to theta."""
        return 2.0 * torch.eye(theta.numel())

    def decrement_tolerance(self) -> float:
        """Return a fixed tolerance."""
        return 0.5


def _status(converged: bool) -> convergence.Convergence:
    return convergence.Convergence(
        converged, convergence.StopCriterion.DECREMENT, 0.1, 0.5, 3
    )


def test_newton_reads_the_model_curvature() -> None:
    optimizer, _ = CurvedModel(
        {"optimizer": "newton", "constant": True}
    ).make_optimizer_and_schedule()
    assert isinstance(optimizer, newton.Newton)
    assert optimizer.hessian(torch.zeros(3)).shape == (3, 3)
    assert callable(optimizer.tolerance) and optimizer.tolerance() == 0.5


def test_newton_tolerance_overrides_the_model() -> None:
    optimizer, _ = CurvedModel(
        {"optimizer": "newton", "constant": True, "newton_tolerance": 1e-3}
    ).make_optimizer_and_schedule()
    assert isinstance(optimizer, newton.Newton)
    assert optimizer.tolerance == 1e-3


def test_newton_refuses_a_model_without_a_tolerance() -> None:
    class HessianOnly(Model):  # pylint: disable=too-few-public-methods
        """Model with a Hessian but no decrement tolerance."""

        def hessian(self, theta: torch.Tensor) -> torch.Tensor:
            """Return the identity, sized to theta."""
            return torch.eye(theta.numel())

    with pytest.raises(errors.InvalidArgumentValueError, match="decrement_tolerance"):
        HessianOnly({"optimizer": "newton"}).make_optimizer_and_schedule()


def test_newton_training_defaults_fill_only_unset_fields() -> None:
    given = {"optimizer": "newton", "iterations": 7, "newton_max_iter": 12}
    hyperparameters = Model(given).hyperparameters
    assert (hyperparameters.batch_size, hyperparameters.scheduler) == (-1, None)
    assert hyperparameters.iterations == 7
    assert "batch_size" not in hyperparameters.model_fields_set
    assert Model({"optimizer": "newton"}).hyperparameters.iterations == 30


def test_newton_training_defaults_leave_the_callers_config_alone() -> None:
    given = regression.TruncatedRegressionConfig(optimizer="newton")
    Model(given)
    assert given.batch_size != -1


def test_sgd_keeps_the_model_defaults() -> None:
    default = regression.TruncatedRegressionConfig()
    assert Model({}).hyperparameters.batch_size == default.batch_size


def test_should_stop_once_the_optimizer_converges() -> None:
    model = CurvedModel({"optimizer": "newton", "constant": True})
    assert model.should_stop() == (False, None)
    model.make_optimizer_and_schedule()
    model.required_optimizer.state[next(model.parameters())]["convergence"] = _status(
        False
    )
    assert model.should_stop() == (False, None)
    status = _status(True)
    model.required_optimizer.state[next(model.parameters())]["convergence"] = status
    assert model.should_stop() == (True, status)


def test_a_subclass_extends_should_stop_with_super() -> None:
    class Budgeted(CurvedModel):  # pylint: disable=too-few-public-methods
        """Model that also stops on a condition of its own."""

        out_of_budget = False

        def should_stop(self):
            stop, reason = super().should_stop()
            if stop:
                return stop, reason
            return self.out_of_budget, "budget" if self.out_of_budget else None

    model = Budgeted({"optimizer": "newton", "constant": True})
    model.make_optimizer_and_schedule()
    assert model.should_stop() == (False, None)
    model.out_of_budget = True
    assert model.should_stop() == (True, "budget")
    status = _status(True)
    model.required_optimizer.state[next(model.parameters())]["convergence"] = status
    assert model.should_stop() == (True, status)

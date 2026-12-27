# Author: pstefanou12@
"""Tests for the delphi.configs Pydantic models.

These lock in the invariants established when the optimizer, scheduler and
dataset groups were extracted: that every hyperparameter the library reads is
declared, that the declared defaults match the values that were actually in
effect beforehand, and that the four previously-colliding field names stay
distinct.
"""

import ast
import pathlib
import re

import pydantic
import pytest

import delphi
from delphi.base import errors
from delphi.configs import base, dataset, optimizers, schedulers
from delphi.configs.distributions.truncated import exponential_family
from delphi.configs.stats import linear
from delphi.configs.stats.truncated import lqr
from delphi.configs.stats.truncated import regression as regression_configs

# Anchored on the package rather than counting parents up from this file,
# which a move of this module silently breaks.
_DELPHI_ROOT = pathlib.Path(delphi.__file__).parent


def test_every_hyperparameter_delphi_reads_is_declared() -> None:
    """No hyperparameter access in delphi.delphi falls through undeclared."""
    source = (_DELPHI_ROOT / "delphi.py").read_text()
    read = set(re.findall(r"self\.hp\.([A-Za-z_0-9]+)", source))
    # model_dump and friends are pydantic's API, not hyperparameters.
    read = {name for name in read if not name.startswith("model_")}
    undeclared = read - set(base.DelphiConfig.model_fields) - {"optimizer_sections"}
    assert not undeclared, f"undeclared fields read by delphi.py: {sorted(undeclared)}"


def test_no_defensive_hyperparameter_reads_remain() -> None:
    """delphi.delphi reads declared attributes, not getattr with a fallback."""
    source = (_DELPHI_ROOT / "delphi.py").read_text()
    assert "getattr(self.hp" not in source
    assert "_get_arg(" not in source


def test_dataset_fields_come_from_the_dataset_config() -> None:
    """Dataset concerns are declared once and inherited, not per model."""
    dataset_fields = set(dataset.DatasetConfig.model_fields)
    assert dataset_fields == {"val", "workers", "shuffle", "batch_size", "normalize"}
    for model in (
        linear.LinearModelConfig,
        exponential_family.TruncatedExponentialFamilyDistributionConfig,
    ):
        assert dataset_fields <= set(model.model_fields)


def test_unread_dataset_fields_are_not_declared() -> None:
    """pin_memory and drop_last were never read, so they are gone."""
    declared = set(base.DelphiConfig.model_fields)
    for name in ("pin_memory", "drop_last"):
        assert name not in declared


def test_batch_size_accepts_the_full_batch_sentinel() -> None:
    """-1 means "use the whole training set", per make_train_and_val."""
    assert regression_configs.TruncatedRegressionConfig(batch_size=-1).batch_size == -1


def test_required_lqr_fields_must_be_supplied() -> None:
    """Fields the old specs marked REQ have no default."""
    with pytest.raises(pydantic.ValidationError):
        # mypy also rejects this, which is the point: the fields are required.
        lqr.TruncatedLQRConfig()  # type: ignore[call-arg]


def test_unknown_keys_are_ignored_but_warn() -> None:
    """Callers pass one flat dict, so extra keys warn rather than raise."""
    # Splatting a caller-supplied dict is exactly what DelphiModel.__init__ does.
    hyperparameters = {"not_a_field": 1, "epochs": 3}
    with pytest.warns(UserWarning, match="ignores unknown hyperparameters"):
        config = regression_configs.TruncatedRegressionConfig(**hyperparameters)  # type: ignore[arg-type]
    assert config.epochs == 3


def test_dependent_variant_overrides_only_defaults() -> None:
    """The LDS config differs from the regression config by defaults alone."""
    regression = regression_configs.TruncatedRegressionConfig(optimizer="sgd")
    dynamical = regression_configs.TruncatedLinearDynamicalSystemConfig()
    fisher_schedule = regression.config_as(optimizers.SGDConfig).scheduler
    assert regression.shuffle is True
    assert isinstance(fisher_schedule, schedulers.FisherLRConfig)
    assert dynamical.shuffle is False
    assert dynamical.config_as(optimizers.SGDConfig).scheduler is None
    assert set(regression_configs.TruncatedRegressionConfig.model_fields) <= set(
        type(dynamical).model_fields
    )


def test_only_independent_data_fits_by_newton_unless_told_otherwise() -> None:
    """A dynamical system's guarantee needs one causal step per pair."""
    generic = regression_configs.TruncatedRegressionConfig(num_samples=50)
    dynamical = base.resolve(
        regression_configs.TruncatedLinearDynamicalSystemConfig, generic
    )
    assert isinstance(generic.optimizer, optimizers.NewtonConfig)
    assert isinstance(dynamical.optimizer, optimizers.SGDConfig)
    assert dynamical.num_samples == 50


def _dotted(node: ast.AST) -> str:
    """Return the dotted name of an attribute chain, or ""."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def test_configs_construct_nothing() -> None:
    """The configs declare names; delphi.delphi builds the torch objects.

    Checked on the syntax tree so docstrings naming the torch class a section
    describes do not count; a Tensor type annotation is also fine. What must
    not appear is a reference to torch.optim, which would mean a config had
    started constructing optimizers or schedulers.
    """
    for path in (_DELPHI_ROOT / "configs").rglob("*.py"):
        # This module lives under configs/ and names torch.optim deliberately.
        if "tests" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Attribute):
                name = _dotted(node)
                assert "optim" not in name.split("."), f"{path} references {name}"


def test_resolve_builds_defaults_and_mappings() -> None:
    """None gives every default; a mapping overrides as keyword arguments."""
    config_class = regression_configs.TruncatedRegressionConfig
    assert base.resolve(config_class, None) == config_class()
    assert base.resolve(config_class, {"epochs": 4}) == config_class(epochs=4)


def test_resolve_copies_an_instance() -> None:
    """The caller's instance is never the one a model goes on to mutate."""
    given = regression_configs.TruncatedRegressionConfig(
        optimizer={"name": "sgd", "lr": 0.5}
    )
    resolved = base.resolve(regression_configs.TruncatedRegressionConfig, given)
    assert resolved == given
    assert resolved is not given
    resolved.config_as(optimizers.SGDConfig).lr = 0.1
    assert given.config_as(optimizers.SGDConfig).lr == 0.5


def test_resolve_keeps_a_subclass_instance() -> None:
    """A subclass declares every field the requested config does."""
    given = regression_configs.TruncatedUnknownVarianceRegressionConfig(
        optimizer={"name": "sgd", "lr": 0.5}
    )
    resolved = base.resolve(regression_configs.TruncatedRegressionConfig, given)
    assert resolved == given


def test_resolve_lifts_a_parent_instance() -> None:
    """A parent's set fields override; the rest take the child's defaults."""
    parent = regression_configs.TruncatedRegressionConfig(
        optimizer={"name": "sgd", "lr": 0.5}
    )
    child = regression_configs.TruncatedLinearDynamicalSystemConfig
    resolved = base.resolve(child, parent)
    assert resolved == child(optimizer={"name": "sgd", "lr": 0.5})
    assert resolved.shuffle is False


@pytest.mark.parametrize(
    "hyperparameters",
    [linear.LassoConfig(), [("epochs", 5)]],
    ids=["unrelated_config", "sequence"],
)
def test_resolve_rejects_other_types(hyperparameters) -> None:
    """Neither an unrelated config nor a non-mapping is guessed at."""
    with pytest.raises(
        errors.InvalidArgumentTypeError, match="TruncatedRegressionConfig"
    ):
        base.resolve(regression_configs.TruncatedRegressionConfig, hyperparameters)


def test_newton_declares_its_training_defaults() -> None:
    """Full batch, no schedule, its budget; an epoch budget stands alone."""
    config = exponential_family.WarmStartedExponentialFamilyDistributionConfig
    newton_config = config(optimizer={"name": "newton", "max_iter": 12})
    resolved = newton_config.training_config()
    assert resolved.batch_size == -1
    assert resolved.optimizer_sections["main"].scheduler is None
    assert resolved.iterations == resolved.warm_start_iterations == 12
    by_epochs = config(
        optimizer={"name": "newton", "initial_draws": 50}, epochs=3
    ).training_config()
    assert by_epochs.epochs == 3 and by_epochs.iterations is None
    assert by_epochs.num_samples == 50
    assert config().training_config() == config()

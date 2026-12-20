# Author: pstefanou12@
"""Optimizers by role, and checkpoints that resume a run exactly."""

import pytest
import torch as ch
import torch.utils.data

from delphi.base import errors
from delphi.configs import base
import delphi.delphi
from delphi.stats.linear import lasso
import delphi.trainer
import delphi.training
from delphi.utils import constants

_ITERATIONS = 16
_OPTIMIZERS = {
    "a": {
        "name": "sgd",
        "lr": 0.1,
        "momentum": 0.9,
        "scheduler": {"name": "step", "step_size": 2, "gamma": 0.5},
    },
    "b": {
        "name": "sgd",
        "lr": 0.2,
        "momentum": 0.5,
        "scheduler": {"name": "step", "step_size": 1, "gamma": 0.9},
    },
}


class Pair(delphi.delphi.DelphiModel[base.DelphiConfig]):
    """Two disjoint scalars with a loss each, which it steps itself.

    Role ``b`` skips every batch whose first feature is a multiple of 6, and
    its loss draws noise from the global generator the run seeded.
    """

    defaults = base.DelphiConfig
    owns_updates = True

    def __init__(self, hyperparameters, generator=None):
        super().__init__(hyperparameters=hyperparameters, generator=generator)
        self.a = ch.nn.Parameter(ch.zeros((), dtype=ch.float64))
        self.b = ch.nn.Parameter(ch.zeros((), dtype=ch.float64))

    def parameter_groups_for(self, role):
        if role == "main":
            return [{"params": [self.a]}]
        return [{"params": [getattr(self, role)]}]

    def train_batch(self, batch):
        features, target = batch
        losses = {
            "a": (self.a - target).square().mean(),
            "b": (self.b + target + 0.1 * ch.randn((), dtype=ch.float64))
            .square()
            .mean(),
        }
        updates = {}
        for role, loss in losses.items():
            optimizer = self.optimizers[role]
            optimizer.zero_grad()
            loss.backward()
            if role == "b" and int(features[0, 0]) % 6 == 0:
                continue
            optimizer.step()
            updates[role] = 1
        return delphi.training.StepResult(
            loss=sum(losses.values()).detach(),
            metrics={
                f"loss_{role}": float(loss.detach()) for role, loss in losses.items()
            },
            updates=updates,
        )

    def compute_val_loss(self, batch, criterion=None):
        return (self.a - batch[1]).square().mean()


def _loader() -> torch.utils.data.DataLoader:
    """Four batches of three rows, in a fixed order."""
    features = ch.arange(12, dtype=ch.float64).reshape(12, 1)
    targets = ch.linspace(1.0, 2.0, 12, dtype=ch.float64)
    return torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(features, targets), batch_size=3
    )


def _settings(**overrides) -> dict:
    return {
        "iterations": _ITERATIONS,
        "optimizers": _OPTIMIZERS,
        "record_params_every": 1,
        **overrides,
    }


def _fit(model, checkpoint=None, callbacks=None) -> delphi.training.ProcedureResult:
    loader = _loader()
    return delphi.trainer.Trainer.fit(
        model, loader, loader, checkpoint=checkpoint, callbacks=callbacks
    )


def test_every_role_emits_its_own_updates_and_advances_its_own_schedule():
    events = []
    model = Pair(_settings(iterations=6))
    result = _fit(model, callbacks={"on_update": [lambda t, m, e: events.append(e)]})
    # Iterations 1, 3 and 5 take the batches that skip role b.
    committed = {"a": 6, "b": 3}
    assert result.final.updates == committed
    for role, count in committed.items():
        seen = [event.index for event in events if event.role == role]
        assert seen == list(range(1, count + 1))
    assert sorted({event.role for event in events}) == ["a", "b"]
    lr_a = model.optimizers["a"].param_groups[0]["lr"]
    lr_b = model.optimizers["b"].param_groups[0]["lr"]
    assert lr_a == pytest.approx(0.1 * 0.5 ** (6 // 2))
    assert lr_b == pytest.approx(0.2 * 0.9**3)


def test_a_skipped_update_advances_nothing():
    model = Pair(_settings(iterations=1))
    result = _fit(model)
    assert result.final.updates == {"a": 1}
    assert model.optimizers["b"].state_dict()["state"] == {}
    assert model.optimizers["b"].param_groups[0]["lr"] == 0.2
    assert model.b.item() == 0.0


def _interrupted_and_resumed(tmp_path, **settings):
    """Fit uninterrupted, then in two halves through a checkpoint file."""
    straight = Pair(_settings(**settings), ch.Generator().manual_seed(7))
    whole = _fit(straight)
    first = Pair(
        _settings(
            iterations=_ITERATIONS // 2,
            checkpoint_every=1,
            checkpoint_dir=str(tmp_path),
            **{k: v for k, v in settings.items() if k != "iterations"},
        ),
        ch.Generator().manual_seed(7),
    )
    _fit(first)
    checkpoint = ch.load(tmp_path / constants.CKPT_NAME_LATEST, weights_only=False)
    # A different seed shows that the checkpoint restores the generators.
    second = Pair(_settings(**settings), ch.Generator().manual_seed(99))
    resumed = _fit(second, checkpoint=checkpoint)
    return straight, whole, second, resumed, checkpoint


def test_resuming_at_an_epoch_matches_the_uninterrupted_run_exactly(tmp_path):
    straight, whole, second, resumed, checkpoint = _interrupted_and_resumed(tmp_path)
    assert checkpoint[constants.CheckpointKey.EPOCH] == 2
    assert checkpoint[constants.CheckpointKey.BATCH_IN_EPOCH] == 0
    assert ch.equal(second.a, straight.a) and ch.equal(second.b, straight.b)
    for role in ("a", "b"):
        assert (
            second.optimizers[role].state_dict()
            == straight.optimizers[role].state_dict()
        )
        assert (
            second.schedules[role].state_dict() == straight.schedules[role].state_dict()
        )
    assert resumed.final.updates == whole.final.updates
    assert resumed.final.iterations == whole.final.iterations
    assert ch.equal(resumed.final.train_losses, whole.final.train_losses)
    assert ch.equal(resumed.final.val_losses, whole.final.val_losses)
    assert resumed.final.best_index == whole.final.best_index
    assert ch.equal(resumed.final.best_params, whole.final.best_params)
    assert ch.equal(second.generator.get_state(), straight.generator.get_state())


def test_resuming_inside_an_epoch_skips_the_batches_already_taken():
    saved = []

    def capture(trainer, model, event):  # pylint: disable=unused-argument
        if event.iteration == 6:
            saved.append(trainer.checkpoint_state())

    def epochs(log):
        def record(trainer, model, event):  # pylint: disable=unused-argument
            log.append((event.epoch, event.train_loss, event.train_metrics))

        return record

    straight_epochs: list = []
    resumed_epochs: list = []
    straight = Pair(_settings(val_interval=6), ch.Generator().manual_seed(7))
    whole = _fit(
        straight,
        callbacks={
            "on_validation_end": [capture],
            "on_epoch_end": [epochs(straight_epochs)],
        },
    )
    keys = constants.CheckpointKey
    assert saved[0][keys.EPOCH] == 1 and saved[0][keys.BATCH_IN_EPOCH] == 2
    second = Pair(_settings(val_interval=6), ch.Generator().manual_seed(99))
    resumed = _fit(
        second,
        checkpoint=saved[0],
        callbacks={"on_epoch_end": [epochs(resumed_epochs)]},
    )
    assert ch.equal(second.a, straight.a) and ch.equal(second.b, straight.b)
    assert ch.equal(resumed.final.train_losses, whole.final.train_losses)
    assert resumed.final.updates == whole.final.updates
    # The resumed epoch's means include the batches taken before the save.
    assert resumed_epochs == straight_epochs[1:]


@pytest.mark.parametrize(
    "event, settings",
    [
        ("on_update", {}),
        ("on_validation_end", {"val_interval": 1}),
    ],
)
def test_a_checkpoint_inside_an_update_or_accumulation_is_refused(event, settings):
    class Line(delphi.delphi.DelphiModel[base.DelphiConfig]):
        defaults = base.DelphiConfig

        def __init__(self, hyperparameters):
            super().__init__(hyperparameters=hyperparameters)
            self.mu = ch.nn.Parameter(ch.zeros(1, dtype=ch.float64))

        def loss(self, batch, criterion=None):
            return (self.mu - batch[1]).square().mean()

        def compute_val_loss(self, batch, criterion=None):
            return self.loss(batch)

    def take(trainer, model, _event):  # pylint: disable=unused-argument
        trainer.checkpoint_state()

    model = Line({"iterations": 4, "accumulate_grad_batches": 2, **settings})
    with pytest.raises(errors.InvalidArgumentValueError, match="between updates"):
        _fit(model, callbacks={event: [take]})


def test_a_checkpoint_from_another_phase_or_other_roles_is_refused():
    saved = []
    model = Pair(_settings(iterations=4))
    _fit(
        model,
        callbacks={
            "on_epoch_end": [lambda t, m, e: saved.append(t.checkpoint_state())]
        },
    )
    checkpoint = saved[0]
    with pytest.raises(ValueError, match="saved in 'phase 2'"):
        _fit(Pair(_settings()), checkpoint={**checkpoint, "phase": "phase 2"})
    single = {k: v for k, v in _settings().items() if k != "optimizers"}
    single["optimizer"] = {"name": "sgd", "lr": 0.1, "scheduler": None}
    with pytest.raises(ValueError, match="optimizers"):
        _fit(Pair(single), checkpoint=checkpoint)


def test_a_solver_without_an_optimizer_resumes_exactly(tmp_path):
    ch.manual_seed(0)
    features = ch.randn(30, 5, dtype=ch.float64)
    targets = features[:, 0] - 2 * features[:, 1] + 0.1 * ch.randn(30, dtype=ch.float64)

    def solver(**settings):
        model = lasso.Lasso(
            0.05, hyperparameters={"iterations": 20, "tolerance": 1e-30, **settings}
        )
        model._set_data(features, targets)  # pylint: disable=protected-access
        return model

    straight = solver()
    delphi.trainer.Trainer.fit(straight, None, None)
    first = solver(iterations=10, checkpoint_every=1, checkpoint_dir=str(tmp_path))
    delphi.trainer.Trainer.fit(first, None, None)
    checkpoint = ch.load(tmp_path / constants.CKPT_NAME_LATEST, weights_only=False)
    assert not checkpoint[constants.CheckpointKey.OPTIMIZERS]
    second = solver()
    resumed = delphi.trainer.Trainer.fit(second, None, None, checkpoint=checkpoint)
    assert resumed.iterations == 20
    for name, value in second.training_state().items():
        assert ch.as_tensor(value).equal(ch.as_tensor(straight.training_state()[name]))
    for name in ("objective_", "gap_"):
        assert getattr(second, name) == getattr(straight, name)


def test_a_checkpoint_of_one_optimizer_and_scheduler_still_loads(tmp_path):
    first = Pair(
        _settings(iterations=4, checkpoint_every=1, checkpoint_dir=str(tmp_path))
    )
    _fit(first)
    new = ch.load(tmp_path / constants.CKPT_NAME_LATEST, weights_only=False)
    keys = constants.CheckpointKey
    old = {
        keys.EPOCH: 1,
        keys.MODEL: new[keys.MODEL],
        keys.OPTIMIZER: new[keys.OPTIMIZERS]["a"],
        keys.SCHEDULER: new[keys.SCHEDULERS]["a"],
        keys.RANDOM_STATES: {},
    }
    single = Pair(_settings(optimizers=None, optimizer={**_OPTIMIZERS["a"]}), None)
    single.make_optimizer_and_schedule()
    # The model's optimizer is "main", as the baseline's was.
    with pytest.warns(DeprecationWarning, match="single optimizer"):
        single._load_checkpoint(old)  # pylint: disable=protected-access
    assert single.optimizers["main"].state_dict() == first.optimizers["a"].state_dict()
    assert single.schedules["main"].state_dict() == first.schedules["a"].state_dict()


def test_a_periodic_checkpoint_waits_for_a_pending_accumulation(tmp_path):
    class Line(delphi.delphi.DelphiModel[base.DelphiConfig]):
        defaults = base.DelphiConfig

        def __init__(self, hyperparameters):
            super().__init__(hyperparameters=hyperparameters)
            self.mu = ch.nn.Parameter(ch.zeros(1, dtype=ch.float64))

        def loss(self, batch, criterion=None):
            return (self.mu - batch[1]).square().mean()

        def compute_val_loss(self, batch, criterion=None):
            return self.loss(batch)

    def line(directory):
        return Line(
            {
                "epochs": 2,
                "accumulate_grad_batches": 2,
                "checkpoint_every": 1,
                "checkpoint_dir": str(directory),
            }
        )

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            ch.zeros(3, 1, dtype=ch.float64), ch.ones(3, dtype=ch.float64)
        ),
        batch_size=1,
    )
    latest = tmp_path / "whole" / constants.CKPT_NAME_LATEST
    deferred = []

    def read(trainer, model, event):  # pylint: disable=unused-argument
        # Before the second epoch's own save, the file holds the deferred one.
        if event.epoch == 2:
            deferred.append(ch.load(latest, weights_only=False))

    whole = line(tmp_path / "whole")
    (tmp_path / "whole").mkdir()
    procedure = delphi.trainer.Trainer.fit(
        whole, loader, loader, callbacks={"on_epoch_end": [read]}
    )
    assert sum(procedure.final.updates.values()) == 3
    saved = deferred[0]
    assert saved[constants.CheckpointKey.BATCH_IN_EPOCH] == 1
    (tmp_path / "resumed").mkdir()
    resumed = line(tmp_path / "resumed")
    delphi.trainer.Trainer.fit(resumed, loader, loader, checkpoint=saved)
    assert ch.equal(resumed.mu, whole.mu)

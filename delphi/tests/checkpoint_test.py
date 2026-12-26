# Author: pstefanou12@
"""Optimizers by role, and checkpoints that resume a run exactly."""

from typing import Optional

import pytest
import torch as ch
import torch.utils.data

from delphi import delphi, training
from delphi import trainer as trainer_lib
from delphi.base import errors
from delphi.configs import base
from delphi.configs.models import psgd
from delphi.projection_sets import projection_set
from delphi.sampling import rng
from delphi.stats.linear import lasso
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


class Pair(delphi.DelphiModel[base.DelphiConfig]):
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
        return training.StepResult(
            losses={role: loss.detach() for role, loss in losses.items()},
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


def _fit(model, checkpoint=None, callbacks=None) -> training.ProcedureResult:
    loader = _loader()
    return trainer_lib.Trainer.fit(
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
    class Line(delphi.DelphiModel[base.DelphiConfig]):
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
    trainer_lib.Trainer.fit(straight, None, None)
    first = solver(iterations=10, checkpoint_every=1, checkpoint_dir=str(tmp_path))
    trainer_lib.Trainer.fit(first, None, None)
    checkpoint = ch.load(tmp_path / constants.CKPT_NAME_LATEST, weights_only=False)
    assert not checkpoint[constants.CheckpointKey.OPTIMIZERS]
    second = solver()
    resumed = trainer_lib.Trainer.fit(second, None, None, checkpoint=checkpoint)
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
    class Line(delphi.DelphiModel[base.DelphiConfig]):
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
    procedure = trainer_lib.Trainer.fit(
        whole, loader, loader, callbacks={"on_epoch_end": [read]}
    )
    assert sum(procedure.final.updates.values()) == 3
    saved = deferred[0]
    assert saved[constants.CheckpointKey.BATCH_IN_EPOCH] == 1
    (tmp_path / "resumed").mkdir()
    resumed = line(tmp_path / "resumed")
    trainer_lib.Trainer.fit(resumed, loader, loader, checkpoint=saved)
    assert ch.equal(resumed.mu, whole.mu)


class Widening(delphi.DelphiModel[psgd.PSGDModelConfig]):
    """A noisy scalar fit in a ball that each phase widens.

    The warm start sets the ball's center, and each phase pulls towards the
    weight it began at; neither is in a state dict.
    """

    defaults = psgd.PSGDModelConfig
    project_initial = False
    fixed_radius = False

    def __init__(self):
        super().__init__(
            hyperparameters={
                "epochs": 2,
                "warm_start_epochs": 2,
                "max_radius": 2.0,
                "rate": 2.0,
                "phases": {"name": "widening_sublevel", "loss_tol": None},
                "optimizer": {"name": "sgd", "lr": 0.1, "momentum": 0.5},
                "record_params_every": 1,
            },
            generator=ch.Generator().manual_seed(3),
        )
        self.weight = ch.nn.Parameter(ch.zeros(1, dtype=ch.float64))
        self.center = ch.zeros(1, dtype=ch.float64)
        self.began = self.center
        self.projection_set: Optional[projection_set.ProjectionSet] = None
        self.radius: Optional[float] = None
        self.warm_start_criterion = lambda *_: self.weight.sum()

    def forward(self, _batch):
        return self.weight

    def compute_loss(self, batch, criterion=None):
        if criterion is not None:
            return criterion()
        noise = ch.randn((), dtype=ch.float64)
        pull = (self.weight - self.began).square().mean()
        return (self.weight - 9.0 + noise).square().mean() + pull

    def pre_phase_hook(self):
        self.began = ch.nn.utils.parameters_to_vector([self.weight]).detach()

    def post_warm_start_hook(self, result):
        self.center = result.final_params.clone()

    def default_projection_set(self):
        return Ball(self.center, 0.5)

    def project_parameters(self, project):
        self.weight.copy_(project(self.weight))


class Ball(projection_set.ProjectionSet):
    """The interval of half-width radius around the anchor."""

    def contains(self, weight):
        return bool((weight - self.anchor).abs() <= self.radius)

    def project(self, weight):
        return weight.clamp(self.anchor - self.radius, self.anchor + self.radius)


def test_a_procedure_resumes_exactly_from_any_stage(tmp_path):
    """From the warm start, the first phase or a later one."""
    saved = []

    def save(trainer, _model, _event):
        path = tmp_path / f"{len(saved)}.pt"
        ch.save(trainer.checkpoint_state(), path)
        saved.append(path)

    straight = _fit(Widening(), callbacks={"on_epoch_end": [save]})
    assert [run.metrics["radius"] for run in straight.phases] == [0.5, 1.0, 2.0]
    assert len(saved) == 8
    for path in saved:
        resumed = _fit(Widening(), checkpoint=ch.load(path, weights_only=False))
        assert resumed.stop_reason == straight.stop_reason
        runs = zip(
            (straight.warm_start, *straight.phases),
            (resumed.warm_start, *resumed.phases),
            strict=True,
        )
        for expected, actual in runs:
            assert actual.param_history.equal(expected.param_history)
            assert actual.val_losses.equal(expected.val_losses)
            assert actual.metrics == expected.metrics


def test_a_checkpoint_restores_the_gpu_random_states(monkeypatch):
    restored = []
    states = [ch.tensor([1], dtype=ch.uint8)]
    monkeypatch.setattr(ch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(ch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(ch.cuda, "get_rng_state_all", lambda: states)
    monkeypatch.setattr(ch.cuda, "set_rng_state_all", restored.append)
    rng.set_state(rng.get_state())
    assert restored == [states]

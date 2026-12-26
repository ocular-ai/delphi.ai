# Author: pstefanou12@
"""Tests for the training lifecycle: Trainer.fit, callbacks and adoption."""

import dataclasses

from cox.store import Store
import pydantic
import pytest
import torch as ch
import torch.utils.data

from delphi import callbacks, delphi, training
from delphi import trainer as trainer_lib
from delphi.algorithms import (
    constrained_regression,
    gradient_descent,
    l1_regression,
    plan,
)
from delphi.configs import base
from delphi.configs.models import psgd
from delphi.projection_sets import projection_set
from delphi.stats.linear import lasso
from delphi.utils import constants

_TARGET = 3.0
_SETTINGS: dict = {"iterations": 4, "lr": 0.1, "record_params_every": 1}


class Mean(delphi.DelphiModel[base.DelphiConfig]):
    """Estimates a mean by squared error."""

    defaults = base.DelphiConfig

    def __init__(self, hyperparameters: dict):
        super().__init__(hyperparameters=hyperparameters)
        self.mu = ch.nn.Parameter(ch.zeros(1))
        self.criterion = lambda pred, targ: ((pred - targ) ** 2).mean()

    def forward(self, x):
        return self.mu.expand(x.size(0))


class AdoptingMean(Mean):
    """Mean that reports the averaged iterate, as an estimator's adopt does."""

    def adopt(self, procedure):
        super().adopt(procedure)
        with ch.no_grad():
            self.mu.copy_(procedure.final.avg_params)


def _loader(batches: int = 10) -> torch.utils.data.DataLoader:
    ch.manual_seed(0)
    n = 20 * batches
    samples = _TARGET + 0.1 * ch.randn(n)
    return torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(ch.zeros(n, 1), samples), batch_size=20
    )


class Recorder:
    """Records every event name, with the event, as an object callback."""

    def __init__(self):
        self.events: list = []

    def __getattr__(self, name):
        if not name.startswith("on_"):
            raise AttributeError(name)
        return lambda trainer, model, event: self.events.append((name, event))

    def __dir__(self):
        return list(callbacks.EVENTS)

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.events]


def test_fit_runs_a_custom_model_and_train_model_still_works():
    loader = _loader()
    procedure = trainer_lib.Trainer.fit(Mean(_SETTINGS), loader, loader)
    assert procedure.iterations == 4
    model = Mean(_SETTINGS)
    trainer = trainer_lib.Trainer(plan.TrainingPlan(model))
    with pytest.warns(DeprecationWarning, match="Trainer.fit"):
        trainer.train_model(loader, loader)
    assert model.procedure is trainer.procedure


def test_events_follow_the_lifecycle_through_interval_validation_and_the_stop():
    recorder = Recorder()
    model = Mean({**_SETTINGS, "val_interval": 2})
    loader = _loader()
    trainer_lib.Trainer.fit(model, loader, loader, callbacks=[recorder])
    updates = ["on_update"]
    assert recorder.names == (
        ["on_fit_start", "on_phase_start", "on_epoch_start"]
        + updates * 2
        + ["on_validation_start", "on_validation_end"]
        + updates * 2
        # The fourth update meets the budget, so no pass follows it.
        + ["on_epoch_end", "on_phase_end", "on_fit_end"]
    )


def test_update_events_carry_the_role_the_index_and_the_batch():
    seen: list = []
    model = Mean(_SETTINGS)
    loader = _loader()
    trainer_lib.Trainer.fit(
        model,
        loader,
        None,
        callbacks={"on_update": [lambda t, m, e: seen.append((t, m, e))]},
    )
    trainer, owner, _ = seen[0]
    assert isinstance(trainer, trainer_lib.Trainer) and owner is model
    events = [event for _, _, event in seen]
    assert [(e.role, e.index, e.iteration) for e in events] == [
        ("main", i, i) for i in range(1, 5)
    ]
    with pytest.raises(dataclasses.FrozenInstanceError):
        events[0].index = 7


def test_a_closure_evaluated_many_times_fires_one_update():
    updates: list = []
    model = Mean({"iterations": 3, "optimizer": "lbfgs", "lbfgs_max_iter": 5})
    trainer_lib.Trainer.fit(
        model,
        _loader(),
        None,
        callbacks={"on_update": [lambda t, m, e: updates.append(e)]},
    )
    assert len(updates) == 3


def test_a_solver_without_an_optimizer_fires_one_event_per_counted_update():
    class Solver(delphi.DelphiModel[base.DelphiConfig]):
        defaults = base.DelphiConfig
        owns_updates = True

        def train_batch(self, batch):
            return training.StepResult(updates={"newton": 2, "refine": 1})

    seen: list = []
    trainer_lib.Trainer.fit(
        Solver(hyperparameters={"iterations": 2}),
        None,
        None,
        callbacks={"on_update": [lambda t, m, e: seen.append(e)]},
    )
    assert [(e.role, e.index) for e in seen] == [
        ("newton", 1),
        ("newton", 2),
        ("refine", 1),
        ("newton", 3),
        ("newton", 4),
        ("refine", 2),
    ]


@pytest.mark.parametrize(
    "bad", [{"on_bogus": [print]}, [type("Obj", (), {"on_bogus": print})()]]
)
def test_an_unknown_event_raises_before_training(bad):
    model = Mean(_SETTINGS)
    with pytest.raises(ValueError, match="on_bogus"):
        trainer_lib.Trainer.fit(model, _loader(), None, callbacks=bad)
    assert model.mu.item() == 0.0 and model.procedure is None


def test_an_object_without_event_methods_raises():
    with pytest.raises(ValueError, match="no on_"):
        trainer_lib.Trainer.fit(Mean(_SETTINGS), _loader(), None, callbacks=[1])


def test_a_raising_callback_aborts_with_the_original_error_and_on_exception():
    recorder = Recorder()

    def explode(trainer, model, event):
        if event.index == 2:
            raise RuntimeError("boom")

    def failing_observer(trainer, model, event):
        raise KeyError("ignored")

    with pytest.raises(RuntimeError, match="boom"):
        trainer_lib.Trainer.fit(
            Mean(_SETTINGS),
            _loader(),
            None,
            callbacks={
                "on_update": [explode],
                "on_exception": [failing_observer, recorder.on_exception],
                "on_fit_end": [recorder.on_fit_end],
            },
        )
    assert recorder.names == ["on_exception"]
    error = recorder.events[0][1].error
    assert isinstance(error, RuntimeError)


def test_on_fit_end_sees_the_parameters_fit_returns_after_adoption():
    seen: list = []
    model = AdoptingMean(_SETTINGS)
    before: list = []
    model_events = {
        "on_phase_end": [lambda t, m, e: before.append(m.mu.item())],
        "on_fit_end": [lambda t, m, e: seen.append((m.mu.item(), m.procedure))],
    }
    trainer_lib.Trainer.fit(model, _loader(), None, callbacks=model_events)
    (observed, procedure), (last,) = seen[0], before
    assert observed == model.mu.item()
    assert procedure is model.procedure
    assert observed != last


def test_post_training_hook_remains_a_deprecated_adoption_shim():
    class Legacy(Mean):
        finished = 0

        def post_training_hook(self):
            self.finished += 1

    model = Legacy(_SETTINGS)
    with pytest.warns(DeprecationWarning, match="adopt"):
        trainer_lib.Trainer.fit(model, _loader(), None)
    assert model.finished == 1


def test_config_callbacks_run_first_and_unknown_names_are_rejected(monkeypatch):
    order: list = []

    class Named:
        def __init__(self, label="named"):
            self.label = label

        def on_fit_start(self, trainer, model, event):
            order.append(self.label)

    monkeypatch.setitem(callbacks.BUILTINS, "named", Named)
    model = Mean({**_SETTINGS, "callbacks": [{"name": "named", "label": "cfg"}]})
    trainer_lib.Trainer.fit(
        model,
        _loader(),
        None,
        callbacks={"on_fit_start": [lambda t, m, e: order.append("local")]},
    )
    assert order == ["cfg", "local"]
    with pytest.raises(pydantic.ValidationError, match="unknown callback"):
        base.DelphiConfig(callbacks=["nope"])


def test_the_store_callback_logs_each_epoch_and_the_config(tmp_path):
    model = Mean(
        {
            **_SETTINGS,
            "iterations": None,
            "epochs": 3,
            "callbacks": [{"name": "store", "path": str(tmp_path)}],
        }
    )
    trainer_lib.Trainer.fit(model, _loader(2), _loader(2))
    (store_dir,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    store = Store(str(tmp_path), exp_id=store_dir.name)
    logs = store[constants.LOGS_TABLE].df
    assert logs["epoch"].tolist() == [1, 2, 3]
    assert logs["train_loss"].notna().all() and logs["val_loss"].notna().all()
    assert len(store["metadata"].df) == 1
    store.close()


def test_checkpoints_need_an_explicit_directory_not_the_store_path(tmp_path):
    store = Store(str(tmp_path / "runs"))
    model = Mean({**_SETTINGS, "checkpoint_every": 1})
    loader = _loader()
    trainer = trainer_lib.Trainer(plan.TrainingPlan(model), store=store)
    trainer.run(loader, loader)
    assert not list(tmp_path.rglob(constants.CKPT_NAME_LATEST))
    assert not list(tmp_path.rglob(constants.CKPT_NAME_BEST))
    store.close()


def test_the_tqdm_setting_still_shows_progress(capsys):
    trainer_lib.Trainer.fit(Mean({**_SETTINGS, "tqdm": True}), _loader(), None)
    assert "Epoch 1" in capsys.readouterr().err


def test_dispatch_calls_nobody_without_a_listener():
    hooks: dict = {}
    for name, listeners in [("none", None), ("update", {"on_update": [print]})]:
        model = Mean(_SETTINGS)
        trainer = trainer_lib.Trainer(plan.TrainingPlan(model), callbacks=listeners)
        trainer.run(_loader(), None)
        hooks[name] = trainer
    assert hooks["none"]._handlers == {}  # pylint: disable=protected-access
    # The hook also advances the schedule, so it counts updates regardless.
    assert hooks["none"]._role_updates == hooks["update"]._role_updates  # pylint: disable=protected-access


def test_record_times_gives_one_wall_time_per_committed_update():
    on = trainer_lib.Trainer.fit(
        Mean({**_SETTINGS, "accumulate_grad_batches": 2, "record_times": True}),
        _loader(),
        None,
    )
    run = on.final
    assert run.update_times.shape == (run.updates["optimizer"],)
    assert bool((run.update_times > 0).all())
    off = trainer_lib.Trainer.fit(Mean(_SETTINGS), _loader(), None)
    assert off.final.update_times.numel() == 0


def test_validation_pass_selects_which_passes_advance_patience():
    def passes(**settings) -> list[float]:
        model = Mean(
            {
                "epochs": 2,
                "lr": 0.1,
                "val_interval": 4,
                **settings,
            }
        )
        loader = _loader(5)
        trainer = trainer_lib.Trainer(plan.TrainingPlan(model))
        trainer.run(loader, loader)
        return trainer.epoch_val_losses

    assert len(passes()) == 2
    # Interval passes at iterations 4 and 8; the epochs' own passes are skipped.
    assert len(passes(validation_pass="interval")) == 2
    with pytest.raises(pydantic.ValidationError, match="val_interval"):
        base.DelphiConfig(validation_pass="interval")


def test_validation_pass_decides_when_the_plateau_scheduler_steps():
    steps: list = []

    class Spy(gradient_descent.GradientDescent):
        def after_validation(self, loss):
            steps.append(loss)

    def count(**settings):
        steps.clear()
        model = Mean({"epochs": 2, "lr": 0.1, "val_interval": 3, **settings})
        loader = _loader(5)
        trainer_lib.Trainer.fit(model, loader, loader, algorithm=Spy)
        return len(steps)

    assert count() == 2
    assert count(validation_pass="interval") == 3


def test_estimators_forward_callbacks_and_report_the_adopted_estimate():
    rng = ch.Generator().manual_seed(0)
    X = ch.randn(60, 4, generator=rng, dtype=ch.float64)
    y = X @ ch.tensor([1.0, 0.0, -2.0, 0.0], dtype=ch.float64)
    seen: dict = {}
    for name, fit in {
        "lasso": lambda cb: lasso.Lasso(l1=0.1).fit(X, y, callbacks=cb),
        "l1": lambda cb: l1_regression.L1Regression().fit(X, y, callbacks=cb),
    }.items():
        model = fit(
            {
                "on_update": [lambda t, m, e: None],
                "on_fit_end": [
                    lambda t, m, e, name=name: seen.__setitem__(name, m.coef_.clone())
                ],
            }
        )
        assert ch.equal(seen[name], model.coef_)
        assert model.coef_.dtype == X.dtype


def test_constrained_regression_gives_inner_solves_no_outer_callbacks():
    ch.manual_seed(0)
    positive = ch.cat([ch.ones(40, 1), ch.randn(40, 1)], 1).double()
    reference = ch.cat([ch.ones(40, 1), ch.randn(40, 1)], 1).double()
    starts: list = []
    fit = constrained_regression.ConstrainedRegression().fit(
        positive,
        reference,
        callbacks={"on_fit_start": [lambda t, m, e: starts.append(m)]},
    )
    assert starts == [fit]


@pytest.mark.parametrize(
    "projection", [abs, projection_set.Unconstrained(ch.zeros(1), 1.0)]
)
def test_the_store_records_a_config_holding_any_projection(tmp_path, projection):
    store = Store(str(tmp_path))
    config = psgd.PSGDModelConfig(projection_set=projection)
    callbacks.StoreCallback(store=store).on_fit_start(
        None, None, callbacks.FitStartEvent(config)
    )
    assert store["metadata"].df["projection_set"][0]
    store.close()

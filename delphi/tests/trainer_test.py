# Author: pstefanou12@
"""Tests for the trainer's procedure: the warm start and the phases."""

import functools

import pytest
import torch as ch
import torch.utils.data

from delphi.algorithms import base as algorithms
from delphi.algorithms import convergence as criteria
from delphi.algorithms import gradient_descent
from delphi.algorithms.plan import TrainingPlan
from delphi.configs import base
import delphi.delphi
import delphi.trainer
import delphi.training
from delphi.utils import constants

_TARGET = 3.0


def _squared_error(pred, targ, offset=0.0):
    return ((pred - (targ + offset)) ** 2).mean()


class Mean(delphi.delphi.DelphiModel[base.DelphiConfig]):
    """Estimates a mean by squared error, keeping the base class's hooks."""

    defaults = base.DelphiConfig

    def __init__(self, hyperparameters: dict):
        super().__init__(hyperparameters=hyperparameters)
        self.mu = ch.nn.Parameter(ch.zeros(1))
        self.criterion = _squared_error

    def forward(self, x):
        return self.mu.expand(x.size(0))


class PhasedMean(Mean):
    """Mean that runs a set number of phases, recording what its hooks see."""

    def __init__(self, hyperparameters: dict, phases: int = 1):
        super().__init__(hyperparameters=hyperparameters)
        self.phases = phases
        self.warm_start_results: list = []
        self.phase_results: list = []
        self.trainings_finished = 0

    def post_warm_start_hook(self, result):
        self.warm_start_results.append(result)

    def post_phase_hook(self, result):
        self.phase_results.append(result)
        if len(self.phase_results) < self.phases:
            return False, None
        return True, f"ran {self.phases} phase(s)"

    def run_metrics(self):
        return {"phase": len(self.phase_results) + 1}

    def adopt(self, procedure):
        super().adopt(procedure)
        self.trainings_finished += 1


def _loader() -> torch.utils.data.DataLoader:
    ch.manual_seed(0)
    samples = _TARGET + 0.1 * ch.randn(200)
    return torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(ch.zeros(200, 1), samples), batch_size=20
    )


def _fit(model: Mean) -> delphi.trainer.ProcedureResult:
    loader = _loader()
    return delphi.trainer.Trainer.fit(model, loader, loader)


_SETTINGS: dict = {"iterations": 100, "lr": 0.1, "record_params_every": 1}


def _phased(phases: int = 1, **hyperparameters) -> PhasedMean:
    return PhasedMean(_SETTINGS | hyperparameters, phases)


def _estimate(params) -> float:
    assert params is not None
    return float(params[0])


def test_a_model_keeping_the_base_hooks_trains_once():
    result = _fit(Mean(_SETTINGS))
    assert len(result.phases) == 1
    assert result.warm_start is None
    assert result.stop_reason == "single phase"
    assert result.final.metrics == {}
    assert _estimate(result.final.avg_params) == pytest.approx(_TARGET, abs=0.05)


def test_a_warm_start_budget_without_a_criterion_raises():
    with pytest.raises(ValueError, match="warm_start_criterion"):
        _fit(_phased(warm_start_iterations=10))


def test_the_warm_start_trains_its_own_criterion_and_hands_over_its_record():
    model = _phased(warm_start_iterations=100)
    model.warm_start_criterion = functools.partial(_squared_error, offset=7.0)
    result = _fit(model)
    (warm,) = model.warm_start_results
    assert warm is result.warm_start
    assert warm.stage is constants.StageKind.WARM_START and warm.phase is None
    assert warm.iterations == 100
    assert _estimate(warm.final_params) == pytest.approx(_TARGET + 7.0, abs=0.05)
    # The phases went back to the model's own criterion and settings.
    assert _estimate(result.final.avg_params) == pytest.approx(_TARGET, abs=0.05)
    assert result.final.iterations == 100
    assert model.hyperparameters.iterations == 100


def test_the_warm_start_stops_on_its_own_criteria():
    model = _phased(
        warm_start_iterations=10_000,
        warm_start_early_stopping=True,
        warm_start_grad_tol=1e-2,
    )
    model.warm_start_criterion = _squared_error
    result = _fit(model)
    assert result.warm_start is not None
    assert (
        result.warm_start.convergence.criterion == criteria.StopCriterion.GRADIENT_NORM
    )
    assert result.warm_start.limit is None
    assert result.warm_start.iterations < 10_000
    assert result.warm_start.config.early_stopping
    # The phases keep their own budget rather than the stage's criteria.
    assert result.final.iterations == 100
    assert not result.final.config.early_stopping


def test_the_model_ends_the_phases_and_sees_each_record():
    model = _phased(phases=3)
    result = _fit(model)
    assert len(result.phases) == 3
    assert model.phase_results == list(result.phases)
    assert result.stop_reason == "ran 3 phase(s)"
    assert result.series("phase") == [1, 2, 3]
    assert result.iterations == 300


def test_max_phases_caps_the_phases():
    result = _fit(_phased(phases=5, max_phases=2))
    assert len(result.phases) == 2
    assert result.stop_reason == "max_phases"


def test_training_finishes_once_however_many_runs():
    model = _phased(phases=3, warm_start_iterations=50)
    model.warm_start_criterion = _squared_error
    _fit(model)
    assert model.trainings_finished == 1


def test_the_trainer_reads_its_estimates_from_the_last_run():
    model = _phased(phases=2)
    loader = _loader()
    procedure = delphi.trainer.Trainer(TrainingPlan(model))
    result = procedure.run(loader, loader)
    assert ch.equal(procedure.avg_params, result.final.avg_params)
    assert ch.equal(procedure.best_params, result.final.best_params)


class CurvedMean(PhasedMean):
    """Mean whose criteria report curvature, recording who asked for it."""

    def __init__(self, hyperparameters: dict):
        super().__init__(hyperparameters=hyperparameters)
        self.curvature_calls: list[str] = []

    def hessian(self, theta=None):  # pylint: disable=unused-argument
        self.curvature_calls.append("main")
        return 2.0 * ch.eye(1)

    def untruncated_hessian(self, theta=None):  # pylint: disable=unused-argument
        self.curvature_calls.append("warm start")
        return 2.0 * ch.eye(1)


def _curved() -> CurvedMean:
    model = CurvedMean(
        {
            "iterations": 50,
            "record_params_every": 1,
            "scheduler": "fisher",
            "warm_start_iterations": 50,
        }
    )
    model.warm_start_criterion = _squared_error
    return model


def test_a_fisher_warm_start_without_its_own_hessian_raises():
    with pytest.raises(ValueError, match="warm_start_hessian"):
        _fit(_curved())


def test_the_warm_start_takes_its_step_sizes_from_its_own_hessian():
    model = _curved()
    model.warm_start_hessian = model.untruncated_hessian
    _fit(model)
    assert model.curvature_calls[0] == "warm start"
    first_main = model.curvature_calls.index("main")
    assert set(model.curvature_calls[first_main:]) == {"main"}


class NewtonSquareRoot(delphi.delphi.DelphiModel[base.DelphiConfig]):
    """Newton's iteration for sqrt(2): a procedure that owns its updates."""

    defaults = base.DelphiConfig
    owns_updates = True

    def __init__(self, hyperparameters: dict):
        super().__init__(hyperparameters=hyperparameters)
        self.root = 1.0

    def train_batch(self, batch):
        del batch
        self.root = 0.5 * (self.root + 2.0 / self.root)
        return delphi.training.StepResult(
            loss=ch.tensor(abs(self.root**2 - 2.0)), updates={"solver": 1}
        )

    def should_stop(self):
        return abs(self.root**2 - 2.0) < 1e-12, "converged"

    def run_metrics(self):
        return {"root": self.root}


def test_a_model_owning_its_updates_trains_without_an_optimizer():
    model = NewtonSquareRoot({"iterations": 50})
    procedure = delphi.trainer.Trainer.fit(model, None, None)
    assert model.optimizer is None and model.schedule is None
    assert procedure.final.convergence.criterion == criteria.StopCriterion.MODEL
    assert procedure.final.convergence.message == "converged"
    assert procedure.iterations < 10
    assert abs(procedure.series("root")[-1] - 2.0**0.5) < 1e-12


class NoisyMean(Mean):
    """Mean whose criterion adds noise, so its fit depends on the RNG."""

    def __init__(self, hyperparameters: dict, generator=None):
        super().__init__(hyperparameters)
        self.generator = generator
        self.criterion = lambda pred, targ: _squared_error(
            pred, targ, offset=ch.randn(())
        )


def _noisy_fit(seed: int) -> ch.Tensor:
    model = NoisyMean(_SETTINGS, ch.Generator().manual_seed(seed))
    _fit(model)
    return model.mu.data.clone()


def test_training_draws_from_the_model_generator_alone():
    # _loader seeds the global RNG, so the state to keep is the one it leaves.
    _loader()
    state = ch.random.get_rng_state()
    first = _noisy_fit(1)
    assert ch.equal(first, _noisy_fit(1))
    assert not ch.equal(first, _noisy_fit(2))
    assert ch.equal(state, ch.random.get_rng_state())


def test_a_checkpoint_carries_the_generator_state(tmp_path):
    model = NoisyMean(
        {**_SETTINGS, "checkpoint_every": 1, "checkpoint_dir": str(tmp_path)},
        ch.Generator().manual_seed(0),
    )
    _fit(model)
    checkpoint = ch.load(tmp_path / constants.CKPT_NAME_LATEST, weights_only=False)
    states = checkpoint[constants.CheckpointKey.RANDOM_STATES]
    model.generator = ch.Generator()
    model._load_checkpoint(checkpoint)  # pylint: disable=protected-access
    assert ch.equal(model.generator.get_state(), states[constants.GENERATOR_STATE])


@pytest.mark.parametrize("iterations, converged", [(50, True), (2, False)])
def test_converged_reads_how_the_last_fit_stopped(iterations, converged):
    model = NewtonSquareRoot({"iterations": iterations})
    assert not model.converged_
    delphi.trainer.Trainer.fit(model, None, None)
    assert model.converged_ is converged


def test_custom_algorithm_controls_a_loader_free_step_without_an_optimizer():
    class Alternating(algorithms.Algorithm):
        def step(self, batch):
            assert batch is None
            return delphi.training.StepResult(
                metrics={"score": 2.0},
                updates={"first": 1, "second": 3},
                stop_reason="done",
            )

    model = Mean(_SETTINGS)
    result = delphi.trainer.Trainer.fit(model, None, None, algorithm=Alternating)
    assert model.optimizer is None
    assert result.iterations == 1
    assert result.final.algorithm == "Alternating"
    assert result.final.updates == {"first": 1, "second": 3}
    assert result.final.convergence.message == "done"
    assert not result.final.train_losses.numel()


def test_accumulation_counts_batches_and_updates_separately():
    model = _phased(iterations=25, accumulate_grad_batches=2, record_params_every=2)
    assert TrainingPlan(model).algorithm is gradient_descent.GradientDescent
    run = _fit(model).final
    assert run.updates == {"optimizer": 12}
    assert run.iterations == 25
    assert run.epochs == 3
    assert run.param_history.size(0) == 6


def test_validation_records_the_pass_average_even_when_training_stops_early():
    model = _phased(iterations=1)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(ch.zeros(2, 1), ch.tensor([0.0, 5.0])),
        batch_size=1,
    )
    run = delphi.trainer.Trainer.fit(model, loader, loader).final
    assert run.val_losses.tolist() == [12.5]
    assert run.best_loss.item() == 12.5
    assert run.limit == delphi.training.Limit.ITERATIONS
    assert run.convergence is None


def test_loss_free_updates_cannot_trigger_loss_convergence():
    class Counter(algorithms.Algorithm):
        def step(self, batch):
            return delphi.training.StepResult(updates={"counter": 1})

    model = Mean({"iterations": 3, "early_stopping": True, "loss_tol": 1})
    trainer = delphi.trainer.Trainer(TrainingPlan(model, algorithm=Counter))
    run = trainer.run(None, None).final
    assert run.limit == delphi.training.Limit.ITERATIONS
    assert trainer.epoch_train_losses == []
    assert run.train_losses.numel() == 0


def test_empty_batch_sampler_cannot_spin_forever():
    loader = torch.utils.data.DataLoader(
        _loader().dataset, batch_size=201, drop_last=True
    )
    with pytest.raises(ValueError, match="no batches"):
        delphi.trainer.Trainer.fit(_phased(), loader, None)


def test_a_limit_and_a_criterion_met_on_the_same_step_are_both_recorded():
    stop = [{"name": "gradient_norm", "tol": 1e9, "window": 1}]
    model = Mean(_SETTINGS | {"iterations": 1, "stop": stop})
    run = _fit(model).final
    assert run.limit == delphi.training.Limit.ITERATIONS
    assert run.convergence.criterion == criteria.StopCriterion.GRADIENT_NORM
    assert run.iterations == 1


def test_a_budget_alone_leaves_the_convergence_unset():
    run = _fit(_phased(iterations=3)).final
    assert run.limit == delphi.training.Limit.ITERATIONS
    assert run.convergence is None


def test_the_epoch_budget_is_recorded_as_a_limit():
    run = _fit(_phased(iterations=None, epochs=2)).final
    assert (run.limit, run.convergence, run.epochs) == (
        delphi.training.Limit.EPOCHS,
        None,
        2,
    )


@pytest.mark.parametrize(
    "settings, reason, detail",
    [
        ({"iterations": 3}, constants.StopReason.MAX_ITERATIONS, None),
        (
            {"iterations": None, "epochs": 1},
            constants.StopReason.MAX_EPOCHS,
            None,
        ),
        (
            {"early_stopping": True, "grad_tol": 1e9, "grad_tol_window": 1},
            constants.StopReason.GRAD_TOL,
            None,
        ),
    ],
)
def test_the_deprecated_stop_reasons_derive_from_the_new_fields(
    settings, reason, detail
):
    run = _fit(_phased(**settings)).final
    with pytest.warns(DeprecationWarning, match="stop_reason"):
        assert run.stop_reason == reason
    with pytest.warns(DeprecationWarning, match="model_stop_reason"):
        assert run.model_stop_reason == detail


def test_the_deprecated_model_stop_reason_is_the_models_message():
    run = delphi.trainer.Trainer.fit(NewtonSquareRoot({"iterations": 50}), None, None)
    with pytest.warns(DeprecationWarning):
        assert run.final.model_stop_reason == "converged"
        assert run.final.stop_reason == constants.StopReason.MODEL_STOP


def test_early_stopping_gates_the_default_gradient_test_in_a_fit():
    settings = {"grad_tol": 1e9, "grad_tol_window": 1}
    assert _fit(_phased(**settings)).final.convergence is None
    run = _fit(_phased(early_stopping=True, **settings)).final
    assert run.iterations == 1
    assert run.convergence.converged


def test_sparse_recording_keeps_the_best_and_final_iterates():
    def fit(every: int) -> delphi.training.RunResult:
        model = _phased(
            iterations=4,
            lr=1.5,
            record_params_every=every,
            validation_pass="interval",
            val_interval=1,
        )
        return _fit(model).final

    dense, sparse = fit(1), fit(5)
    assert len(sparse.param_history) == 1
    assert dense.best_index != len(dense.val_losses) - 1
    assert ch.equal(sparse.best_params, dense.best_params)
    assert ch.equal(sparse.final_params, dense.final_params)


def test_interval_patience_stops_at_the_validation_pass_that_meets_it():
    model = _phased(
        iterations=100,
        early_stopping=True,
        patience=1,
        validation_pass="interval",
        val_interval=10,
    )
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(ch.zeros(200, 1), ch.zeros(200)),
        batch_size=1,
    )
    run = delphi.trainer.Trainer.fit(model, loader, loader).final
    assert run.iterations == 20
    assert run.convergence is not None
    assert run.convergence.criterion is criteria.StopCriterion.PATIENCE

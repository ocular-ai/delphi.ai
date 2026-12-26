# How training works

Every estimator in Delphi fits through the same trainer. This page describes
its parts, the configuration, and how to write a model of your own.

## Ownership

One configuration describes a **fit**. Each component below owns one
decision, and no other component repeats it.

| Component | Owns | Module |
| --- | --- | --- |
| Model | The problem: parameters, objective, domain, optional curvature and measurements, and which estimate a fit reports (`adopt`) | `DelphiModel` in `delphi/delphi.py` |
| Algorithm | One run's update rule. `GradientDescent` takes a committed step per batch; the base `Algorithm` runs a model that owns its updates (`owns_updates=True`) | `delphi/algorithms/` |
| Projector | The feasible set: projects the parameters after each committed update and counts the movement | `delphi/algorithms/projector.py` |
| Phase policy | What happens between runs: whether another follows and how it changes the problem (`SinglePhase`, `WideningSublevel`, or a model's own) | `delphi/algorithms/phases.py`, `widening_sublevel.py`, `multiplier_search.py` |
| Optimizer | The numerical step, selected by name in the config, and its measurements (gradient norm, Newton decrement) | `delphi/optim/`, configured in `delphi/configs/optimizers.py` |
| Criterion | A stopping test over those measurements, which returns a `Convergence` | `delphi/algorithms/convergence.py` |
| Trainer | The loops over phases, epochs and batches, budgets, validation, checkpoints, events and the result | `delphi/trainer.py` |
| Callbacks | Observation only: progress bars, logging, recording | `delphi/callbacks.py` |

Only the trainer loops. It calls `algorithm.step(batch)` once per training
batch, or once per epoch with `None` for a self-contained solver. A
`StepResult` holds an optional detached scalar loss, losses by optimizer
role for a model with several objectives (summed into the loss when it is
omitted, and logged as `loss_<role>`), scalar metrics and the committed
updates by name. With `accumulate_grad_batches=2`, four batches
are four iterations and two updates; only a committed update advances a
schedule, the projection or parameter recording.

## The fit lifecycle

`estimator.fit(data)` builds the loaders and calls
`Trainer.fit(model, train_loader, val_loader)`, which resolves a plan from
the model's config, runs it and hands the result to `model.adopt`.

```text
on_fit_start
optional warm start, then main phases until the phase policy settles:
  on_phase_start                      (model.pre_phase_hook in a main phase)
  fresh Algorithm(stage, model), then each epoch:
    on_epoch_start
    each batch -> algorithm.step -> projection -> on_update per committed update
      every val_interval batches: on_validation_start, on_validation_end
    end-of-epoch validation, epoch-level criteria
    on_epoch_end
  on_phase_end(RunResult)
  policy.evaluate, then policy.settled; prepare_next if another phase follows
model.adopt(procedure)                (the parameters on_fit_end sees)
on_fit_end(ProcedureResult)
```

`on_exception` fires instead when anything raises, then the error
propagates. The warm start emits the phase events too; its stage has
`warm_start=True`. Callbacks only observe. Pass them to a fit as a mapping
from event name to functions, or as objects with some `on_*` methods; name
built-ins (`"progress"`, `{"name": "store", "path": "runs/a"}`) in the
config's `callbacks` list so the run's config records them. Each function
takes `(trainer, model, event)`.

## Stopping rules

A run ends on a **budget**, a **criterion**, or both on the same step. The
run records them separately, since a budget alone never certifies
convergence.

| Test | Set by | Checked | Certifies convergence |
| --- | --- | --- | --- |
| Budget | `iterations` or `epochs`, one of them | Each batch, each epoch | No: `run.limit` |
| `gradient_norm` | `stop`, or `early_stopping` with `grad_tol` and `grad_tol_window` | Each committed update | Yes |
| `decrement` | `stop`, or always under Newton | Each committed update | Yes |
| `loss_change` | `stop`, or `early_stopping` under LBFGS | Each committed update | Yes |
| `loss_tol` | `early_stopping` | Each epoch | Yes |
| `patience` | `early_stopping` | Each epoch | No: ends the run |
| Model | `should_stop` or a step's `convergence` | Each update | Yes |
| Phases | `max_phases`; the phase policy's tolerances | Each phase | A tolerance, yes; the cap, no |

- **Defaults by optimizer.** SGD, Adam and AdamW default to `gradient_norm`,
  LBFGS to `loss_change`, Newton to `decrement`. Only Newton's runs without
  `early_stopping`. `grad_tol` defaults to 0, which leaves the default
  gradient test out. `early_stopping=True` warns when it enables no test:
  set `grad_tol`, `loss_tol`, `patience` or `stop`.
- **Newton under a projection.** At a constrained optimum the full Newton
  step stays long, though the projection undoes it. `decrement` therefore
  tests the part of the step the projection kept.
- **`stop` replaces the defaults.** A listed criterion always runs, whatever
  `early_stopping` says; the first met stops. Each is a section selected by
  `name`, or a bare name for its defaults:
  `"stop": [{"name": "gradient_norm", "tol": 1e-6}, "loss_change"]`.
- **Results.** `run.limit` is the budget reached (`Limit.ITERATIONS`,
  `EPOCHS` or `PHASES`) and `run.convergence` the criterion met, with its
  value, tolerance and step count; both are set when they coincide.
  `Convergence.converged` is False for a test that only ends the run, such
  as patience.
- **Phases.** `procedure.stop_reason` says why no further phase ran,
  `procedure.phase_convergence` is the criterion the last phase met, and
  `procedure.limit` is `Limit.PHASES` when `max_phases` ended the procedure.
  `procedure.converged` (also `model.converged_`) is the overall answer: two
  phases that each exhaust their budget do not converge unless the policy's
  tolerance on the change between their best validation losses is met.

## Configuration

Pass one dictionary or a typed config as `hyperparameters=` to the
estimator. Explicit settings take priority over the estimator's defaults.
Unknown keys are ignored with a warning, except that an optimizer's field
outside its section, such as a top-level `lr`, is an error. `model.hp` holds
the resolved config; the trainer never swaps it out.

```python
import torch as ch
from torch import distributions

from delphi.distributions.truncated import truncated_exponential

population = distributions.Exponential(ch.tensor([1.0])).sample([20000])
S = population[population[:, 0] > 1.0][:3000]

hyperparameters = {
    "optimizer": {"name": "sgd", "lr": 0.01, "momentum": 0.9},
    "iterations": 200,
    "early_stopping": True,
    "stop": [{"name": "gradient_norm", "tol": 1e-3, "window": 10}],
    "phases": {
        "name": "widening_sublevel",
        "schedule": "geometric",
        "rate": 1.5,
        "max_radius": 8.0,
        "loss_tol": 1e-3,
    },
    "max_phases": 4,
    "record_times": True,
    "callbacks": ["progress"],
}
model = truncated_exponential.TruncatedExponential(
    None, hyperparameters=hyperparameters
)
model.fit(S)
```

- **Optimizers** are sections selected by `name` (`sgd`, `adam`, `adamw`,
  `lbfgs`, `newton`, or one registered with
  `DelphiModel.register_optimizer`). A section validates only its own
  method's fields, so Adam's `betas` on SGD is an error. Its `scheduler`
  is a section too: `{"name": "step", "step_size": 10}` or just
  `"fisher"`. A single optimizer has the role `"main"`.
- **Roles.** A model with several optimizers names them,
  `"optimizers": {"generator": {"name": "adam", "lr": 2e-4}, "critic":
  {"name": "adam", "lr": 1e-4}}`, and says which parameters each updates
  with `parameter_groups_for(role)` or `configure_optimizers`. Each role
  has its own scheduler and update count, and `on_update` reports the role.
  `optimizer` and `optimizers` are exclusive.
- **Phases.** `{"name": "single"}` trains once. `{"name":
  "widening_sublevel"}` retrains on a wider sublevel set until the best
  validation loss settles: `schedule` is `auto` (a known radius stays
  fixed, an unknown one grows geometrically), `additive` (+1) or
  `geometric` (times `rate`), up to `max_radius`; `loss_tol`,
  `relative_loss_tol` and `increase_tol` are thresholds on the change in
  the best loss between phases. Fields left out take the estimator's
  defaults, as does a bare name.
- **Projection.** `project=False` disables the optional projection; the
  model still enforces its mathematical domain. `projection_set="default"`
  is the model's set (for the exponential families, the NLL sublevel set). Supply a `ProjectionSet` instance or a function
  such as `lambda w: w.clamp(-5, 5)` for a fixed alternative; it receives the
  joint natural parameters of a distribution or the weight matrix of a
  regression and returns a finite tensor of the same shape, dtype and device.
- **Budgets and recording.** Set one of `epochs` and `iterations`; naming
  one replaces the other's default and naming both is an error.
  `record_params_every` keeps iterates for the `avg_`, `ema_` and `best_`
  estimates, `record_times` the wall time of each committed update, and
  `val_interval` adds mid-epoch validation. `validation_pass` says which
  passes advance patience and a plateau scheduler: `"epoch"` or `"interval"`.
- **Composed configs.** A model that runs another fit holds its config as a
  field: constrained regression's `l1` section configures each inner L1
  solve, apart from its own `max_solves` and `multiplier_tolerance`.

## Results and resume

`model.procedure` holds the record of the last fit.

```python
procedure = model.procedure
run = procedure.final
print(run.algorithm, run.iterations, run.updates)
print(run.limit, run.convergence)
print(procedure.converged, procedure.stop_reason, procedure.phase_convergence)
print(run.config.model_dump())
```

`procedure.warm_start` is separate from `procedure.phases`. Each `RunResult`
holds the algorithm's description, its config, the histories, the update
counts by name, `update_times` and the model's own `metrics`. The estimates
derive from the recorded iterates: `avg_params`, `ema_params`,
`best_params` and `final_params`. A `store` callback logs the config and each
epoch's losses and metrics to a cox store.

A checkpoint carries what a resume needs: the weights, every optimizer and
scheduler by role, the algorithm's and the model's state, the histories, the
phase, the position in the epoch and the random state. `checkpoint_every=n`
saves one to `checkpoint_dir` every `n` epochs, and `trainer.checkpoint_state()`
returns one from a callback at an epoch end or an interval validation. Pass it
to `Trainer.fit` with loaders that replay the same epoch order:

```python
path = f"{directory}/{constants.CKPT_NAME_LATEST}"
checkpoint = ch.load(path, weights_only=False)
trainer.Trainer.fit(
    model, train_loader, val_loader, checkpoint=checkpoint
)
```

The procedure continues in the stage the checkpoint was saved in, the warm
start or any phase, with the finished stages' records and the phase policy
restored. The random states of the CPU, the model's generator and, on a
machine with as many GPUs, CUDA are restored too, so on the CPU the resumed
fit gives the same iterates as an uninterrupted one. Resume through
`Trainer.fit`: an estimator's own `fit` takes no checkpoint.

## Custom models

A model subclasses `DelphiModel[Config]` and sets `defaults`. It supplies a
scalar `compute_loss` (or a `criterion`), and optionally `regularize`,
`hessian` for Newton, `prepare_batch` for work done once per batch, and
`batch_metrics`. `Trainer.fit(model, train_loader, val_loader)` trains it with
no plan or algorithm to write. To build optimizers yourself, override
`configure_optimizers` to return one optimizer, a mapping from role to
optimizer, or `None`; read the config's section with `optimizer_config(role)`.

```python
import torch as ch
from torch.utils import data

from delphi import delphi, trainer
from delphi.configs import base


class Regression(delphi.DelphiModel[base.DelphiConfig]):
    """Linear regression with a ridge penalty and a faster bias."""

    defaults = base.DelphiConfig

    def __init__(self, dims, **kwargs):
        super().__init__(**kwargs)
        self.weight = ch.nn.Parameter(ch.zeros(dims))
        self.bias = ch.nn.Parameter(ch.zeros(()))
        self.penalty = 1.0

    def compute_loss(self, batch, criterion=None):
        x, y = batch
        return (x @ self.weight + self.bias - y).square().mean()

    def regularize(self, batch):
        return self.penalty * self.weight.square().sum()

    def configure_optimizers(self):
        config = self.optimizer_config()
        return ch.optim.SGD(
            [
                {"params": [self.weight]},
                {"params": [self.bias], "lr": 10 * config.lr},
            ],
            lr=config.lr,
        )


x = ch.randn(256, 3)
y = x @ ch.tensor([1.0, -2.0, 0.5]) + 0.3
loader = data.DataLoader(
    data.TensorDataset(x, y), batch_size=32
)
model = Regression(3, hyperparameters={"iterations": 100})
procedure = trainer.Trainer.fit(model, loader, loader)
```

A model that changes its problem between runs supplies a **phase policy** by
defining `make_phase_policy(hp)`, which returns a new policy for each fit. The
trainer calls `evaluate(run)` after each phase for the criterion it met, if
any, by default none; `settled(run)` for the reason no further phase can change the problem,
or `None`; and `prepare_next()` to change it when another phase follows.
`max_phases` still caps them. The next phase builds fresh optimizers and
state.

```python
from delphi.algorithms import phases


class HalvePenalty(phases.PhasePolicy):
    """Train three phases, halving the model's penalty before each."""

    name = "HalvePenalty"

    def __init__(self, model, count=3):
        self._model = model
        self._left = count - 1

    def settled(self, run):
        return "penalty schedule done" if self._left == 0 else None

    def prepare_next(self):
        self._left -= 1
        self._model.penalty /= 2


class Annealed(Regression):
    def make_phase_policy(self, hp):
        return HalvePenalty(self)
```

A solver that makes every update itself sets `owns_updates = True` and
implements `train_batch` returning a `StepResult`; an `Algorithm` subclass
passed to `Trainer.fit(..., algorithm=MyAlgorithm)` replaces the update
rule. The model's `adopt(procedure)` takes the finished fit's result,
before `on_fit_end`: an estimator overrides it, calling `super().adopt`
first, to pick the reported estimate. `post_warm_start_hook` receives the
warm start's record and `post_phase_hook` can still end phases itself.

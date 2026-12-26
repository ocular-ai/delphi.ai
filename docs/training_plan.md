# Delphi training and estimator design

**Design rationale, implemented on [Delphi PR #93][pr].** The baseline the
plan was written against is [`d58b2d1`][base]; inspect it with
`git show d58b2d1:delphi/trainer.py` and the other paths listed below. The
examples describe the API as designed, and the code is the source of truth
where they differ: see
[Deviations from the plan as implemented](#deviations-from-the-plan-as-implemented).
The README's Architecture section documents the implemented API.

The implementation is on #93, built in the order of the
[implementation sequence](#implementation-sequence-and-acceptance-checks).
The plan stays as the reasoning behind that design, and its review
questions record the alternatives considered.

## Deviations from the plan as implemented

- **Truncated linear regression's default phase policy** is
  `widening_sublevel` with every tolerance off, which preserves the
  baseline's `psgd` with the `auto` schedule.
- **`PhasePolicy` has a third method**, `settled(run)`, which says why no
  further phase can change the problem, beside `evaluate` and
  `prepare_next`.
- **Phase criteria reuse `ProcedureStop` string values** cast to
  `StopCriterion`. Follow-up: widen the enum to name them.
- **`grad_tol` still defaults to 0**, so `early_stopping=True` warns when
  no test is set for it to run.
- **A patience stop is a non-converged `Convergence`**: it ends the run
  without certifying convergence.
- **Resume works from any stage.** A checkpoint carries the finished
  stages, the phase policy and the state its own stage began from, which
  the optimizer, projection and preconditioner are rebuilt at. Estimators'
  `fit` takes no checkpoint yet; `Trainer.fit` does.
- **Newton backtracks.** A step that raises the loss is halved on the same
  draws. A regression or classifier doubles its draws when their noise
  stalls the decrement. The lasso and dependent-data regression reject
  Newton.
- **Constrained regression's first solve counts toward `max_solves`.**
- **An inner L1 solve that hits its iteration limit is still used.**
  Ending the search on it made learned truncation sets worse; the search
  counts such solves and names the count in its convergence message.
- **`GradientDescent` still reports `updates={"optimizer": n}`**, while
  `on_update` uses the role `"main"`.
- **Not done:** the adversarial port (step 6) and extracting the lasso's
  `fit_constrained` bisection.

## What the design must make easy

A data scientist should be able to compare three optimizers on the same
truncated Gaussian by changing a few inputs. A researcher writing a GAN
should be able to construct two optimizers in Python without registering
a class or writing a config schema. Both need reliable results, stopping
reasons, and checkpoints from the same trainer. Either should be able to
observe a fit with an ordinary function, without importing a delphi class.

Reviewers should start with the public examples and the
[questions for reviewers](#evidence-and-questions-for-reviewers). The
proposed hook names and config syntax are open to revision. The workflows
above and one shared training loop are the design constraints.

The main entry point stays `estimator.fit(data)`. A custom model can use
`Trainer.fit(model, train_loader, val_loader, ...)` directly; this replaces
the baseline's `Trainer(TrainingPlan(model)).train_model(...)`. Both enter the
same loop and call `Algorithm.step(batch)`. A researcher should never have
to write a training loop to switch a built-in optimizer.

## Public API under review

### Compare built-in methods

Here `phi` is a callable membership oracle, `observed` contains the retained
rows, and `alpha` is the survival probability bound. The same estimator
learns the mean and covariance in all three cases.

```python
# Proposed spelling; the baseline selects the optimizer with a string
# and prefixed fields such as sgd_momentum.
common = {
    "project": True,
    "projection_set": "default",
    "phases": {"name": "widening_sublevel", "schedule": "geometric"},
    "num_samples": 1000,
}

choices = [
    {"name": "sgd", "lr": 0.01, "momentum": 0.9},
    {"name": "adam", "lr": 0.001, "betas": (0.9, 0.999)},
    {"name": "newton", "ridge": 1e-8, "damping_threshold": 0.25},
]

for choice in choices:
    hyperparameters = {**common, "optimizer": choice}
    model = KnownTruncationMultivariateNormal(
        phi, alpha=alpha, hyperparameters=hyperparameters
    )
    model.fit(observed)
    run = model.procedure.final
    print(run.algorithm, run.config.model_dump(), run.updates)
    print(run.limit, run.convergence, model.procedure.converged)
```

The example compares configuration ergonomics. A performance comparison
must also control the split, random draws, budgets, and evaluation metric.
Record resolved settings so differences in defaults remain visible.

- Use one researcher-facing mapping of overrides. Keep ordinary fields
  flat. `"optimizer"` takes a method name (`"sgd"`) or a section whose
  `name` field selects the method. Omit it to use estimator defaults.
- `name` is a Pydantic discriminator: each method's section is validated by
  its own schema, so Adam options on SGD fail without a custom parser.
- A model with several optimizers keys them by role:
  `{"optimizers": {"generator": {"name": "adam", "lr": 2e-4},
  "discriminator": {"name": "adam", "lr": 1e-4}}}`. Two instances of one
  method never collide.
- Resolve estimator defaults, compatible method defaults, then explicit
  overrides. An explicit incompatible combination fails before training.
  For example, reject Newton without curvature and conflicting positive
  iteration and epoch budgets.
- A registry entry pairs a reusable factory with its schema. Adding an
  optimizer leaves other estimators' field sets unchanged. Apply the same
  principle to schedulers and built-in callbacks.
- The public keyword stays `hyperparameters=`; `self.hp` is the internal
  attribute only. The baseline's singular `optimizer` string and prefixed
  fields such as `sgd_momentum` migrate to the sections above. Decide the
  migration policy before changing callers. Keep one internal
  representation throughout the migration.

### Define optimizers in Python

The default `DelphiModel.configure_optimizers()` builds the selected
optimizers from config and `parameter_groups()`. A model can override it.
For example, a GAN can bind separate networks to two instances of Adam.

```python
def configure_optimizers(self):
    return {
        "generator": Adam(self.generator_net.parameters(), lr=2e-4),
        "discriminator": Adam(self.discriminator_net.parameters(), lr=1e-4),
    }
```

The hook returns one optimizer, a mapping from role to optimizer, or no
optimizer for a solver that implements its own updates. Multiple
optimizers require names. The same role names identify the config
sections, update events, schedulers, reports and checkpoint entries.

A model that constructs its own optimizers can expose the learning rates
it wants to tune through its own config. Reject any unused optimizer
override. Register a factory only when it should be selectable by other
estimators. An external callable or custom object may require an explicit
identifier and settings to make an experiment reproducible.

### Observe a fit with functions

```python
history = []

def record_update(trainer, model, update):
    history.append((update.role, update.index))

estimator.fit(observed, callbacks={"on_update": [record_update]})
```

- `fit()` accepts `callbacks`: a mapping from event name to a list of
  functions, or a sequence of objects implementing some `on_*` methods.
  Neither needs a delphi import or subclass. A `Callback` protocol exists
  only for type checking. Estimator `fit` signatures differ (`fit(S)`,
  `fit(X, y)`, `fit(positive, reference)`), so there is no shared `fit` to
  extend. Each of the six estimators that run the trainer gains a
  keyword-only `callbacks=None` and forwards it to one shared
  `DelphiModel` helper that builds and runs the trainer.
- A nested solve (constrained regression's inner L1 fits) does not receive
  the outer callbacks; the outer procedure reports inner results as its
  own metrics.
- Each event passes a frozen dataclass. `on_update` passes
  `UpdateEvent(role, index, iteration, metrics)`: the optimizer's role,
  that role's update count, the training-batch iteration, and the step's
  scalar metrics. The other events pass the matching result object.
- Built-in callbacks (progress bar, experiment store) are selected by name
  in the config, with settings where needed, e.g.
  `"callbacks": ["progress", {"name": "store", "path": "runs/a"}]`, so the
  run config records them. The baseline falls back to `store.path` for
  checkpoints; once the store is a callback, checkpoints need an explicit
  `checkpoint_dir`. Functions passed to `fit()` are ad hoc and are not
  serialized.
- Registration is local to that `fit()` call. Validate event names before
  training. Config-named callbacks run first, then `fit()`-local ones, each
  in registration order.
- Callbacks are read-only observers. They receive the trainer and model
  but must not change parameters, optimizer state, data or RNG state. A
  callback cannot request a stop; early stopping stays an algorithm
  criterion. A callback that raises aborts the fit: `on_exception` fires
  and the original error propagates.
- With no callbacks registered, dispatch costs nothing measurable.

## Ownership and execution

| Component | Owns |
| --- | --- |
| Estimator and `DelphiModel` | Problem, data preparation, parameters, objective, model-specific sampling, domain invariants and reported estimates |
| `Algorithm` | Update order, projection timing, algorithmic convergence and scheduler timing |
| Projector | The feasible set and its current radius, applied after a committed update |
| Phase policy | Evaluating a finished phase and preparing the next one |
| Optimizer | A numerical update and the measurements it exports, such as Newton's squared decrement |
| Criterion | A stopping test over exported measurements, returning a `Convergence` when met |
| `Trainer` | Loops, device placement, hard budgets, validation, event dispatch, recording and checkpoint orchestration |
| Callbacks | Optional external sinks such as progress bars, stores and experiment logs |

A single validated config describes the fit. Bind each component to its
own inputs. Give the trainer explicit execution controls such as epochs
or iterations, device, validation interval, and recording frequency.
Keep the full resolved config on each run for inspection. Avoid separate
public `TrainingPlan` and `RunSettings` inputs duplicating those settings.
A warm start gets its own objective and overrides without replacing the
model's config. Runtime results can remain dataclasses.

### Model hooks and algorithm selection

Keep `forward`, `parameter_groups`, `prepare_batch`, and the estimator's
objective and evaluation methods. Make `loss(batch)` the scalar training
entry for a gradient step. Specify reduction, regularization, and the
warm-start objective in its contract. Keep a validation method for a
batch and `evaluate()` for models that hold their own data. Preserve
model-specific setup and warm-start adoption.

Use a default `configure_algorithm()` to resolve a compatible procedure.
A custom model can override it. Separate phase completion notifications
from the decision to continue. The trainer passes the completed
procedure to `model.adopt(procedure)` before `on_fit_end`. Move the
generic model's Newton-specific tolerance requirement to an optional
capability of models using that method.

### Update rules, projection and phases

The baseline chains `GradientDescent`, `PSGD` and `ProgressiveSublevel`.
That chain mixes three concerns, and it routes Newton with a sublevel set
through a class named `PSGD`, which obscures what ran. Compose them instead.

- **Update rule.** `GradientDescent(optimizer, criteria)` applies any
  optimizer's update, including Newton's, and tests the stopping criteria
  after each committed update (see [Stopping](#stopping)). Newton and
  gradient descent share the loop: both call `optimizer.step(closure)`
  followed by the same domain and projection hooks. They differ in the
  stopping test and the defaults, so there is no separate Newton
  algorithm. A method gets its own algorithm only if its update order
  cannot be expressed as `optimizer.step(closure)` plus hooks, such as a
  line search the closure cannot express. The standalone Newton optimizer
  stays usable with PyTorch.
- **Projector.** Applies optional projection after a committed update: a
  built-in set, a supplied set, or a callable. Mandatory domain
  constraints hold even when projection is disabled.
- **Phase policy.** `evaluate(run)` reports any convergence criterion the
  finished phase met; `prepare_next()` changes the problem, such as
  widening the radius. Examples: `SinglePhase` (the default),
  `WideningSublevel(schedule, max_radius, tolerances)`, and the
  constrained-regression multiplier search. Continuation methods such as a
  decreasing lasso penalty reuse the same interface. The config selects it
  with a `phases` section discriminated by `name`. The baseline selects
  this with two fields, `algorithm` and `projection_schedule`, which map
  as follows: `gradient_descent` has no projector and `SinglePhase`;
  `psgd` has a projector and `SinglePhase` (the exponential families
  already force its schedule to `fixed`); `progressive_sublevel` becomes
  `WideningSublevel`, with `additive` or `geometric` as its schedule and
  `auto` keeping the estimator's default.
- During a warm start the projector and phase policy are inactive, as in
  the baseline.
- The trainer evaluates every finished phase, including the one that
  reaches `max_phases`, records the criterion it met, and calls
  `prepare_next()` only if another phase will run.
- "PSGD" names a configuration (SGD, a projector, `SinglePhase`), not a
  class. `run.algorithm` reports all three parts.

### Stopping

- The optimizer exports measurements; criteria interpret them; the
  algorithm applies the criteria. A criterion is a small object:

  ```python
  class Criterion(Protocol):
      def check(self, metrics: Mapping[str, float]) -> Optional[Convergence]:
          ...

  GradientNorm(tol=1e-4, window=5)  # mean recorded gradient norm
  Decrement(tolerance=None)         # squared Newton decrement
  LossChange(tol=1e-9)              # change in training loss
  ```

  `check` reads the metrics of the latest committed update and returns a
  `Convergence` when its test is met. A criterion keeps its own state,
  such as the window of gradient norms. Each optimizer declares the
  metric names it exports, so a criterion whose metric is missing raises
  before training instead of never stopping.
- Each optimizer's registry entry pairs a factory, its options schema and
  its default criteria: `GradientNorm` for SGD and Adam, `Decrement` for
  Newton, `LossChange` for LBFGS. The config can replace or extend them,
  e.g. `"stop": [{"name": "decrement"}, {"name": "gradient_norm",
  "tol": 1e-6}]`; the first criterion met stops the run. This replaces the
  baseline's `isinstance(optimizer, newton.Newton)` branches in
  `GradientDescent`, its hardcoded gradient-norm test in
  `Algorithm.after_step`, and `convergence.check_decrement`.
- `Decrement` takes the model's `decrement_tolerance()` when `tolerance` is
  None, read when the criterion is checked, so a tolerance that tracks the
  draw count stays current. It ignores a repaired solve, which cannot
  certify convergence. Newton exports `squared_decrement` and `repaired`
  in its step metrics, as the baseline's `NewtonDiagnostics` does.
- The model's completion signal (`should_stop`) stays a separate check
  after the criteria.
- Baseline fields migrate to criteria: `grad_tol` and `grad_tol_window`
  become `GradientNorm`, and `newton_tolerance` becomes `Decrement`. The
  epoch-level tests, `loss_tol` and `patience`, stay epoch checks.
- `early_stopping` stays, with its default `False`, so SGD and Adam keep
  running their full budget unless asked otherwise. A default criterion is
  either a convergence test, which always runs (Newton's `Decrement`), or
  an early-stopping test, which runs only with `early_stopping=True`
  (`GradientNorm`, `LossChange`, `loss_tol`, `patience`). An explicit
  `"stop"` list always runs, since explicit settings override defaults.
  `warm_start_early_stopping` keeps the same meaning for the warm start.
  The default stays `False` because the first-order tests are unreliable
  under sampling noise: a mini-batch gradient norm levels off at the noise
  rather than reaching zero, the validation loss is a Monte Carlo
  estimate, and the averaged iterate assumes the full budget ran. A
  noise-aware rule for SGD is a later change.
- The trainer limits work. The algorithm interprets evidence. Each run
  records `limit: Optional[Limit]`, an enum of the budget reached
  (iterations, epochs or phases), and `convergence:
  Optional[Convergence]` (`delphi/algorithms/convergence.py` on #93). Both
  are set when a budget and a criterion are reached on the same step. A
  limit alone cannot prove convergence. These replace the baseline's
  `RunResult.stop_reason` and `model_stop_reason`, and
  `ProcedureResult.converged` is read from the last phase's `convergence`
  instead of being inferred from reason enums by `Algorithm.converged`.
  Migrate every reader in the same change: the trainer's log,
  `delphi/algorithms/summary.py`, `delphi/oracle.py`,
  `DelphiModel.converged_`, and `_stop_reason` in `experiments/methods.py`
  (#100).
- A gradient tolerance tests a norm, optionally over a window. At a
  constrained optimum the gradient can be nonzero. Use a projected
  optimality test where justified and document assumptions for custom
  projectors, e.g. a `ProjectedGradientNorm` criterion.
- For truncated distributions, the model estimates conditional moments.
  `num_samples` controls draws per evaluation. The current
  `newton_max_draws` limits adaptive gradient draw growth to a multiple of
  the training row count. It is a sampling budget. Keep it with the
  estimator and record the actual draws. Document how a sampling noise
  estimate affects any automatic tolerance. Ordinary models need none of
  these fields.

### Events

There is one model and one loop. A model hook performs work the estimator
requires. Callbacks observe. Model and callback interfaces need only
overlap where both have work. Start with the events below and add one only
when a consumer needs it.

```text
on_fit_start
  optional warm start, then main phases
    on_phase_start (also for the warm start, flagged on the stage)
      on_epoch_start
        algorithm.step
          on_update per committed update, after projection and domain handling
        optional interval validation (on_validation_start / on_validation_end)
      end-of-epoch validation
      on_epoch_end with aggregate training and validation metrics
    on_phase_end with RunResult
on_fit_end with the adopted result
on_exception
```

- `on_update` fires once per committed update and carries the optimizer's
  role. It is emitted from an optimizer step post-hook registered after
  the domain and projection hooks, so a model's `train_batch` that calls
  `optimizer.step()` directly still fires it. A closure evaluated three
  times for one update produces one event. A solver without an optimizer
  emits one event per update it counts in `StepResult.updates`, without
  intermediate parameter states.
  A GAN with five discriminator steps and one generator step in a batch
  produces six. Observers see the final valid parameters for each update.
  A skipped update fires nothing and advances no scheduler or history.
- `on_fit_end` fires once, after the model adopts the result. Adoption
  moves from the estimator's `fit` into a model hook the trainer calls,
  `model.adopt(procedure)`, so a custom model driven by `Trainer.fit` gets
  the same guarantee. The parameters `on_fit_end` observes equal those
  available when `fit()` returns. In the baseline, `post_training_hook()`
  runs inside `Trainer.train_model`, before the estimator assigns
  `self.procedure`.
- Gradient clipping and accumulation belong to the algorithm, so there are
  no backward or pre-step events.
- Report exceptions to `on_exception`, preserve the original failure, and
  never report successful completion after one.
- Callbacks are optional. Turning off logging must leave the mathematical
  procedure unchanged. Fit results, model selection, and checkpoint
  correctness cannot depend on a callback being installed.

### Results, validation, model selection and resume

Keep `StepResult`, `RunResult` and `ProcedureResult`. Support named losses,
metrics and completed update counts. A loss-free step has no loss entry.
Choose the monitored metric and minimization or maximization explicitly
when a single validation loss is insufficient.

Timings and traces are results, not callbacks: `RunResult` records a
sparse parameter history (the existing `record_params_every`) and, new,
wall time per update (`record_times`). Experiments depend on them.

Record the observed best value, iteration, and corresponding state together.
Parameter history may be sparse or disabled. Keep the final iterate
available independently of the last sampled history entry. Separate
optional parameter traces from moving averages and best-state retention.

The config states which validation passes advance patience and the plateau
scheduler: end-of-epoch passes (the default) or interval passes. A fit
without epochs, such as an online learner, uses interval passes.

A resumable checkpoint needs model parameters, every optimizer and
scheduler by role, algorithm state, progress counters, random state, and
any precision state. The first implementation resumes only at update and
epoch boundaries, never mid-accumulation, and records how the next data
item is identified. The model's random generator keeps the name
`generator`, torch's convention and the keyword #85 added to every
estimator; a model holding a network names it otherwise, e.g.
`generator_net`.

### Solvers without a conventional optimizer

Use the existing Lasso, L1 regression and constrained regression procedures
to test the abstraction. Preserve their public estimators. Move reusable
FISTA, primal-dual interior-point, and multiplier search logic into
algorithm modules as each is specified and tested.

Constrained regression uses an inner L1 solve. Keep the outer search
budget and multiplier gap separate from the inner iteration limit, duality
gap and feasibility residuals. Compose an L1 config instead of inheriting
its fields. The outer phase policy invokes the inner fit and reports a
failed inner solve. Only the outer policy understands the nesting. Define
whether initialization counts toward the solve limit.

## Implementation sequence and acceptance checks

Follow [Development order](../AGENTS.md#development-order) for **each** step:
contracts first, then tests that fail for the expected reason (or pass,
for a behavior-preserving refactor), then the implementation, then the
affected suites. Each step is its own PR, stacked on the previous one,
starting after #96 merges. The checks below are examples of distinct
risks to cover. Keep integration coverage separate and small.

0. **Baseline timing.** Before any change, time Newton and PSGD fits and
   the regression suite under the fixed measurement protocol, with the
   decision rule written down. Every later step reruns it; the loop
   rewrite must not slow these fits.
1. **Public acceptance case, results and lifecycle.** One public truncated
   Gaussian estimator selects SGD, Adam or Newton through the baseline's
   config spelling (this already works) and accepts a plain callback
   function (new), and a custom model runs through `Trainer.fit`. The
   callback, `on_fit_end` and `Trainer.fit` tests fail first.
   Specify `delphi/training.py`, `delphi/trainer.py` and the hooks in
   `delphi/delphi.py`. Test that
   `on_fit_end` observes the parameters `fit()` returns. Use synthetic
   metric sequences to test best-state retention: with validation at
   updates 1, 2 and 3, snapshots every five updates, and the best metric
   at 3, the returned parameters must match update 3. Use a recording
   callback to verify event order during interval validation and a stop
   at the budget boundary.
2. **Optimizer setup.** Narrow `delphi/configs/base.py` and replace the
   combined schema in `delphi/configs/optimizers.py` with discriminated
   sections. `configure_optimizers()` replaces `_create_optimizer`; the
   model already stores `optimizers` as a dict. Test default resolution,
   incompatible keys, a bare method name, and a registered factory with
   small parameter tensors. Verify a config swap leaves the caller's input
   and subsequent fits unchanged.
3. **Algorithm, projector and phase policy.** Specify the changes to
   `delphi/algorithms/` and `delphi/optim/newton.py`. Test each criterion
   directly on synthetic metric sequences: met, not met, a missing metric,
   and `Decrement` ignoring a repaired solve. Check a hand-solvable
   quadratic, a constrained boundary optimum, a repaired Newton solve, and
   a phase that converges exactly at `max_phases`. Use a deterministic
   projection to count updates during accumulation.
4. **Multiple optimizers and resume.** Use two disjoint scalar parameters
   and two optimizers of the same type under two roles. Verify independent
   updates, named losses, per-optimizer schedules, and that the next update
   after a checkpoint round trip equals the next update of an uninterrupted
   run. Check a solver with no optimizer as a separate case.
5. **Estimator migration**, one PR per family, each keeping its numerical
   recovery tests and updating the README and migration examples:
   a. the truncated exponential families and the known-truncation normal;
   b. truncated regression, probit and logistic;
   c. unknown-truncation estimators;
   d. lasso and L1 regression (FISTA, interior point);
   e. constrained regression, the nested solve, as a phase policy.
6. **Adversarial port.** `delphi/adversarial/` does not run today (no
   Pydantic config). Port it to the agreed hooks as its own PR; it is the
   GAN-style consumer of named optimizers.

For focused verification, use commands such as
`just test delphi/tests/trainer_test.py` and
`just test delphi/algorithms/tests/gradient_descent_test.py` on the PR
baseline. Follow the shared-code verification rules in `AGENTS.md` when
the trainer or other base modules change.

## Evidence and questions for reviewers

The following are baseline observations with the proposed answers. Please
challenge them with a concrete counterexample or smaller interface.

| Baseline observation | Proposal |
| --- | --- |
| [Optimizer settings][config] inherit every method's fields. | One section per optimizer, discriminated by `name` and validated by its own schema. |
| [The model][model] has both singular and plural optimizer storage. [Checkpointing][checkpoint] saves one optimizer. | Multiple optimizers are a mapping keyed by role, used by config, events and checkpoints. |
| [The current loop][loop] passes the last batch loss to an epoch hook during both training and validation. | The reduced event list above; per-update events carry the role. |
| [Phase control][phases] checks the cap before the phase hook, and [fit end][fitend] runs before the estimator adopts the result. | Evaluate every finished phase; record `limit` and `convergence` separately; fire `on_fit_end` after adoption. |
| [Projected updates][projection] also manage radius growth, and `ProgressiveSublevel` inherits from `PSGD`. | Compose an update rule, a projector and a phase policy. |
| [`GradientDescent`][newton] special-cases Newton's decrement test. | Per-optimizer default criteria over exported metrics; no Newton algorithm. |
| [Constrained regression][outer] replaces the outer iteration budget and launches inner fits. | The multiplier search is a phase policy; which inner diagnostics must survive, and what happens when a subproblem fails? |

Also review the migration from the existing config spellings. Identify
breaking changes, give an example of any ambiguous input, and distinguish
issues that block the first change from later extensions.

[pr]: https://github.com/ocular-ai/delphi.ai/pull/93
[base]: https://github.com/ocular-ai/delphi.ai/tree/d58b2d1
[config]: https://github.com/ocular-ai/delphi.ai/blob/d58b2d1/delphi/configs/optimizers.py#L129
[model]: https://github.com/ocular-ai/delphi.ai/blob/d58b2d1/delphi/delphi.py#L140
[checkpoint]: https://github.com/ocular-ai/delphi.ai/blob/d58b2d1/delphi/trainer.py#L662
[loop]: https://github.com/ocular-ai/delphi.ai/blob/d58b2d1/delphi/trainer.py#L384
[phases]: https://github.com/ocular-ai/delphi.ai/blob/d58b2d1/delphi/trainer.py#L216
[fitend]: https://github.com/ocular-ai/delphi.ai/blob/d58b2d1/delphi/trainer.py#L190
[projection]: https://github.com/ocular-ai/delphi.ai/blob/d58b2d1/delphi/algorithms/psgd.py#L139
[newton]: https://github.com/ocular-ai/delphi.ai/blob/d58b2d1/delphi/algorithms/gradient_descent.py#L84
[outer]: https://github.com/ocular-ai/delphi.ai/blob/d58b2d1/delphi/algorithms/constrained_regression.py#L150

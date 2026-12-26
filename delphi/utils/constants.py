# Author: pstefanou12@
"""Constants used throughout the delphi library."""

from enum import StrEnum

EVAL_LOGS_SCHEMA = {"test_loss": float, "time": float}

LOGS_TABLE = "logs"
EVAL_LOGS_TABLE = "eval"

CKPT_NAME = "checkpoint.pt"
BEST_APPEND = ".best"
CKPT_NAME_LATEST = CKPT_NAME + ".latest"
CKPT_NAME_BEST = CKPT_NAME + BEST_APPEND


class ProcedureStage(StrEnum):
    """Training procedure stage identifiers."""

    TRAIN = "train"
    VAL = "val"


class StopReason(StrEnum):
    """Stop reasons recorded by the Trainer when a stop criterion fires."""

    GRAD_TOL = "grad_tol"
    LOSS_TOL = "loss_tol"
    EARLY_STOP = "early_stop"
    MAX_ITERATIONS = "max_iterations"
    MAX_EPOCHS = "max_epochs"
    MODEL_STOP = "model_stop"


class ProcedureStop(StrEnum):
    """Reasons for ending a sequence of optimization phases."""

    SINGLE = "single phase"
    PHASE_LIMIT = "max_phases"
    FIXED = "fixed_radius"
    INACTIVE = "radius_not_binding"
    RADIUS_LIMIT = "max_radius"
    ABSOLUTE = "phase_loss_converged"
    RELATIVE = "phase_relative_loss_converged"
    INCREASE = "phase_loss_increasing"


class AlgorithmType(StrEnum):
    """Learning procedures available in an estimator configuration."""

    GRADIENT = "gradient_descent"
    PROJECTED = "psgd"
    SUBLEVEL = "progressive_sublevel"


class StageKind(StrEnum):
    """The two kinds of run a procedure makes: one warm start, then phases."""

    WARM_START = "warm start"
    PHASE = "phase"


class PhasePolicyType(StrEnum):
    """Phase policies a ``phases`` config section selects by ``name``."""

    SINGLE = "single"
    WIDENING_SUBLEVEL = "widening_sublevel"


class WideningSchedule(StrEnum):
    """How ``widening_sublevel`` grows the projection radius between phases."""

    AUTO = "auto"
    ADDITIVE = "additive"
    GEOMETRIC = "geometric"


class Estimator(StrEnum):
    """The iterates a fit reports estimates at, as ``{estimator}_coef_``.

    Attributes:
        AVG: Mean of the iterates after the burn-in. The one the guarantees
            are about; use this.
        EMA: Bias-corrected exponential moving average of the iterates.
        FINAL: The last iterate.
        BEST: The iterate with the lowest validation loss.
    """

    AVG = "avg"
    EMA = "ema"
    FINAL = "final"
    BEST = "best"


class OptimizerType(StrEnum):
    """Built-in optimizer type identifiers."""

    SGD = "sgd"
    LBFGS = "lbfgs"
    ADAM = "adam"
    ADAMW = "adamw"
    NEWTON = "newton"


class SchedulerType(StrEnum):
    """Built-in learning-rate scheduler type identifiers."""

    CYCLIC = "cyclic"
    COSINE = "cosine"
    LINEAR = "linear"
    STEP = "step"
    MULTI_STEP = "multi_step"
    EXPONENTIAL = "exponential"
    REDUCE_ON_PLATEAU = "reduce_on_plateau"
    INVERSE_TIME = "inverse_time"
    FISHER = "fisher"


class CheckpointKey(StrEnum):
    """Standard keys used in checkpoint dicts."""

    MODEL = "model"
    OPTIMIZER = "optimizer"
    SCHEDULER = "scheduler"
    EPOCH = "epoch"
    RANDOM_STATES = "random_states"
    TRAINING_STATE = "training_state"
    BEST_LOSS = "best_loss"
    OPTIMIZERS = "optimizers"
    SCHEDULERS = "schedulers"
    ALGORITHM = "algorithm"
    ITERATIONS = "iterations"
    BATCH_IN_EPOCH = "batch_in_epoch"
    PHASE = "phase"
    PROGRESS = "progress"
    BEST_MODEL = "best_model"
    EPOCH_MEANS = "epoch_means"
    # The runs before this one, the phase policy, and the state the current
    # run began from, which its setup is rebuilt at.
    WARM_START = "warm_start"
    WARM_START_MODEL = "warm_start_model"
    COMPLETED = "completed"
    POLICY = "policy"
    STAGE_START = "stage_start"


# The model generator's key in a checkpoint's random-state sub-dict.
GENERATOR_STATE = "generator"
# The default torch generator, seeded from the model's for the run.
GLOBAL_STATE = "global"
# The global generator as the epoch under way began, so a resume replays it.
EPOCH_STATE = "epoch"

# Author: pstefanou12@
"""Estimators compared by the experiments, behind one ``fit`` signature.

Each method fits one truncated sample and returns a ``Fit``: the canonical
parameters, the wall time of the fit alone, the iterations and why it
stopped. A method that does not apply to a scenario, or whose dependency is
missing, returns a ``Fit`` whose status says it was skipped, so a grid runs
to completion on any machine.

Usage::

    from experiments import methods
    from experiments.configs import base

    method = methods.build(base.NEWTON)
    fit = method.fit(family, scenario, sample, generator)
    fit.parameters, fit.seconds, fit.status
"""

import dataclasses
import math
import time
from typing import Any, Optional, Protocol

import numpy as np
import torch as ch

from delphi.base import errors
from delphi.datasets import synthetic
from experiments.configs import base as base_configs
from experiments.families import base, normal

OK = "ok"
R_UNAVAILABLE = "skipped: R unavailable"


@dataclasses.dataclass(frozen=True)
class Fit:
    """The outcome of fitting one sample.

    Attributes:
        parameters: Canonical parameters, or None when skipped.
        seconds: Wall time of the fit, excluding imports and data.
        iterations: Optimizer steps, or None for a closed form.
        stop_reason: Why the optimizer stopped, if it says.
        status: ``"ok"``, or why the method was skipped.
    """

    parameters: Optional[base.Parameters]
    seconds: float = math.nan
    iterations: Optional[int] = None
    stop_reason: Optional[str] = None
    status: str = OK


def skipped(reason: str) -> Fit:
    """Return the Fit of a method that did not run."""
    return Fit(None, status=reason)


class Method(Protocol):
    """An estimator that fits a truncated sample."""

    def fit(
        self,
        family: base.Family,
        scenario: base.Scenario,
        sample: synthetic.TruncatedSample,
        generator: ch.Generator,
    ) -> Fit:
        """Fit the sample and time the fit."""


class Naive:
    """The MLE that ignores the truncation."""

    def fit(self, family, scenario, sample, generator) -> Fit:
        del scenario, generator
        start = time.perf_counter()
        parameters = family.naive(sample.samples)
        return Fit(parameters, time.perf_counter() - start, stop_reason="closed_form")


class ExactMLE:
    """The truncated MLE from the exact NLL: the optimization-free reference."""

    def fit(self, family, scenario, sample, generator) -> Fit:
        del generator
        start = time.perf_counter()
        parameters = family.exact_mle(scenario, sample.samples)
        seconds = time.perf_counter() - start
        if parameters is None:
            return skipped("skipped: no exact NLL for this scenario")
        return Fit(parameters, seconds, stop_reason="converged")


def _stop_reason(model: Any) -> tuple[Optional[int], Optional[str]]:
    """Return a fitted delphi model's iterations and stop reason.

    The one place that reads the procedure, whose stopping API is in flux.
    """
    procedure = model.procedure
    if procedure is None:
        return None, None
    reason = procedure.stop_reason
    return procedure.iterations, None if reason is None else str(reason)


@dataclasses.dataclass(frozen=True)
class _StandardizedOracle:
    """The oracle of the set in standardized coordinates ``(x - loc) / scale``."""

    phi: synthetic.Oracle
    loc: ch.Tensor
    scale: ch.Tensor

    def __call__(self, x: ch.Tensor) -> ch.Tensor:
        return self.phi(x * self.scale + self.loc)


@dataclasses.dataclass(frozen=True)
class Delphi:
    """A delphi estimator at given hyperparameters: PSGD, Newton or Adam.

    Attributes:
        hyperparameters: Passed to the family's estimator.
        estimate: The iterate reported: ``avg``, ``ema``, ``final``, ``best``.
        standardize: Fit ``(x - mean) / sd`` and map the estimates back, as
            the family tests do; a fixed SGD step size is tuned for unit
            scale, so unscaled data leaves PSGD near its start.
    """

    hyperparameters: dict[str, Any]
    estimate: str = "avg"
    standardize: bool = True

    def fit(self, family, scenario, sample, generator) -> Fit:
        samples = sample.samples
        if self.standardize:
            loc, scale = samples.mean(0), samples.std(0)
            scenario = dataclasses.replace(
                scenario, phi=_StandardizedOracle(scenario.phi, loc, scale)
            )
            samples = (samples - loc) / scale
        model = family.estimator(scenario, self.hyperparameters, generator)
        start = time.perf_counter()
        model.fit(samples)
        seconds = time.perf_counter() - start
        parameters = family.parameters(getattr(model, f"{self.estimate}_"))
        if self.standardize:
            parameters = family.unstandardize(parameters, loc, scale)
        iterations, reason = _stop_reason(model)
        return Fit(parameters, seconds, iterations, reason)


class Scipy:
    """The 1-d truncated normal MLE by ``scipy.optimize`` on the exact NLL."""

    def fit(self, family, scenario, sample, generator) -> Fit:
        del family, generator
        if not isinstance(scenario, normal.GaussianScenario) or (
            scenario.config.dims != 1
        ):
            return skipped("skipped: scipy fits the 1-d normal only")
        try:
            # The experiments group's, which CI's environment lacks.
            # pylint: disable=import-outside-toplevel,import-error
            import scipy.optimize
            import scipy.stats
        except ImportError:
            return skipped("skipped: scipy unavailable")
        x = sample.samples.double().numpy().reshape(-1)
        direction = float(scenario.normal[0])
        bound = scenario.offset / direction

        def nll(point: np.ndarray) -> float:
            loc, log_scale = point
            scale = math.exp(log_scale)
            edge = (bound - loc) / scale
            if direction > 0:
                log_mass = scipy.stats.norm.logsf(edge)
            else:
                log_mass = scipy.stats.norm.logcdf(edge)
            log_density = scipy.stats.norm.logpdf(x, loc, scale).mean()
            return float(log_mass - log_density)

        start = time.perf_counter()
        result = scipy.optimize.minimize(
            nll, np.array([x.mean(), math.log(x.std())]), method="L-BFGS-B"
        )
        seconds = time.perf_counter() - start
        loc, log_scale = result.x
        parameters = {
            "loc": ch.tensor([loc], dtype=ch.float64),
            "covariance_matrix": ch.tensor(
                [[math.exp(2.0 * log_scale)]], dtype=ch.float64
            ),
        }
        reason = "converged" if result.success else str(result.message)
        return Fit(parameters, seconds, int(result.nit), reason)


class RTmvtnorm:
    """R's ``tmvtnorm::mle.tmvnorm`` on a box, through rpy2."""

    def fit(self, family, scenario, sample, generator) -> Fit:
        del family, generator
        box = scenario.box() if isinstance(scenario, normal.GaussianScenario) else None
        if box is None:
            return skipped("skipped: tmvtnorm fits boxes only")
        try:
            # pylint: disable=import-outside-toplevel,import-error
            from rpy2 import robjects
            from rpy2.robjects import numpy2ri, packages
        except (ImportError, OSError, ValueError) as e:
            return skipped(f"{R_UNAVAILABLE} (rpy2: {e})")
        try:
            tmvtnorm = packages.importr("tmvtnorm")
        except packages.PackageNotInstalledError:
            return skipped(f"{R_UNAVAILABLE} (tmvtnorm missing)")
        x = sample.samples.double().numpy()
        # numpy2ri makes a 1-d array an R array, which tmvtnorm rejects.
        lower, upper = (robjects.FloatVector(end.tolist()) for end in box)
        with (robjects.default_converter + numpy2ri.converter).context():
            start = time.perf_counter()
            result = tmvtnorm.mle_tmvnorm(x, lower=lower, upper=upper)
            seconds = time.perf_counter() - start
        coefficients = robjects.r["coef"](result)
        parameters = _tmvtnorm_parameters(
            list(coefficients.names), np.asarray(coefficients), x.shape[1]
        )
        details = robjects.r("function(fit) fit@details")(result)
        iterations = int(details.rx2("counts")[0])
        converged = int(details.rx2("convergence")[0]) == 0
        return Fit(parameters, seconds, iterations, "converged" if converged else "")


def _tmvtnorm_parameters(
    names: list[str], values: np.ndarray, dims: int
) -> base.Parameters:
    """Return the parameters from tmvtnorm's ``mu_i`` and ``sigma_i.j`` names."""
    loc = ch.zeros(dims, dtype=ch.float64)
    covariance = ch.zeros(dims, dims, dtype=ch.float64)
    for name, value in zip(names, values, strict=True):
        kind, index = name.split("_")
        if kind == "mu":
            loc[int(index) - 1] = float(value)
        else:
            row, col = (int(i) - 1 for i in index.split("."))
            covariance[row, col] = covariance[col, row] = float(value)
    return {"loc": loc, "covariance_matrix": covariance}


def build(config: base_configs.MethodConfig) -> Method:
    """Return the method a config describes.

    Raises:
        errors.InvalidArgumentValueError: If the kind is unknown.
    """
    if config.kind == "delphi":
        return Delphi(dict(config.hyperparameters), config.estimate)
    kinds: dict[str, type] = {
        "naive": Naive,
        "exact_mle": ExactMLE,
        "scipy": Scipy,
        "r_tmvtnorm": RTmvtnorm,
    }
    if config.kind not in kinds:
        raise errors.InvalidArgumentValueError(f"unknown method {config.kind!r}.")
    return kinds[config.kind]()

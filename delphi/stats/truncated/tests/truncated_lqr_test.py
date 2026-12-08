# Author: pstefanou12@
"""Test suite for evaluating truncated lqr algorithm."""

import math
from typing import Optional

import pytest
import torch as ch

from delphi.base import errors
from delphi.configs.stats import linear
from delphi.configs.stats.truncated import lqr
import delphi.oracle
from delphi.stats.truncated import truncated_lqr

_COLLECTORS = ["generate_samples_A", "generate_samples_B"]


class _LinearSystem:  # pylint: disable=too-few-public-methods
    """``x_{t+1} = x_t A + u_t B + w_t``, observed while ``|x_{t+1}| <= bound``."""

    def __init__(
        self,
        transition: ch.Tensor,
        control: ch.Tensor,
        bound: float = math.inf,
        seed: int = 0,
    ):
        self.transition, self.control, self.bound = transition, control, bound
        self.noise_var = ch.eye(transition.size(0))
        self.generator = ch.Generator().manual_seed(seed)
        self.calls = 0

    def __call__(
        self, x_t: ch.Tensor, u_t: ch.Tensor
    ) -> Optional[tuple[ch.Tensor, ch.Tensor]]:
        self.calls += 1
        noise = ch.randn(x_t.shape, generator=self.generator)
        x_next = x_t @ self.transition + u_t @ self.control + noise
        if x_next.abs().max() > self.bound:
            return None
        return x_next, u_t

    def phi(self, x: ch.Tensor) -> ch.Tensor:
        """Return whether each row of x lies in the box."""
        return (x.abs() <= self.bound).all(-1, keepdim=True)


def _warm_model(system: _LinearSystem, **hyperparameters):
    """Return a 1-d model past the cold start, its estimates the truth."""
    model = truncated_lqr.TruncatedLQR(
        system,
        1,
        1,
        hyperparameters={
            "phi": delphi.oracle.Identity(),
            "R": 5.0,
            "U_A": 1.0,
            "U_B": 1.0,
            "delta": 0.5,
            "gamma": 2.0,
            "num_traj_gen_samples_A": 1,
            "num_traj_gen_samples_B": 1,
            **hyperparameters,
        },
    )
    model.A_hat_, model.B_hat_ = system.transition, system.control
    return model


@pytest.mark.parametrize("collector", _COLLECTORS)
def test_a_collector_stops_at_its_step_budget(collector):
    system = _LinearSystem(ch.tensor([[0.5]]), ch.tensor([[1.0]]))
    model = _warm_model(system, T_gen_samples_A=2, T_gen_samples_B=2)
    states, _, _ = getattr(model, collector)()
    assert states.size(0) == 2
    # The A collector's excitation step records no row.
    assert system.calls == (3 if collector == "generate_samples_A" else 2)


@pytest.mark.parametrize("collector", _COLLECTORS)
def test_a_never_truncated_trajectory_exhausts_the_call_budget(collector):
    system = _LinearSystem(ch.tensor([[0.5]]), ch.tensor([[1.0]]))
    model = _warm_model(system, max_generator_calls=5)
    with pytest.raises(errors.SamplingBudgetExceeded, match="max_generator_calls"):
        getattr(model, collector)()
    assert system.calls == 5


def _fit(system: _LinearSystem, steps: int) -> truncated_lqr.TruncatedLQR:
    """Fit a model to system's trajectories, steps rows per collection."""
    dims = system.transition.size(0)
    model = truncated_lqr.TruncatedLQR(
        system,
        dims,
        dims,
        hyperparameters={
            "phi": system.phi,
            "alpha": 0.5,
            "R": 5.0 * math.sqrt(dims),
            "U_A": 1.0,
            "U_B": 1.0,
            "delta": 0.5,
            "gamma": 2.0,
            "repeat": 1,
            "T_phase_one": steps,
            "T_phase_two": steps,
            "T_gen_samples_A": steps,
            "T_gen_samples_B": steps,
        },
        generator=ch.Generator().manual_seed(1),
    )
    model.fit()
    return model


def _spectral_error(estimate: ch.Tensor, truth: ch.Tensor) -> float:
    return float(ch.linalg.matrix_norm(estimate - truth, ord=2))  # pylint: disable=not-callable


# The final fit sees 2000 rows, a standard error near 0.03, and eight seeds
# missed by at most 0.085; least squares on them misses A by about 0.2 and B
# by about 0.4.
def test_fit_recovers_a_1d_system():
    system = _LinearSystem(ch.tensor([[0.5]]), ch.tensor([[1.0]]), bound=2.0)
    model = _fit(system, 1000)
    assert _spectral_error(model.A_, system.transition) < 0.15
    assert _spectral_error(model.B_, system.control) < 0.15


# Eight seeds missed by at most 0.14; least squares on the same 2000 rows
# misses B by about 0.25.
def test_fit_recovers_a_2d_system():
    transition = ch.tensor([[0.5, 0.1], [0.0, 0.4]])
    system = _LinearSystem(transition, ch.eye(2), bound=2.5)
    model = _fit(system, 1000)
    assert _spectral_error(model.A_, transition) < 0.2
    assert _spectral_error(model.B_, ch.eye(2)) < 0.2


_LQR_HYPERPARAMETERS = {
    "phi": delphi.oracle.Identity(),
    "R": 10.0,
    "U_A": 1.0,
    "U_B": 1.0,
    "delta": 0.1,
    "gamma": 2.0,
    "target_thickness": 1.0,
    "lr": 0.5,
}


def test_a_config_instance_configures_like_its_dict():
    given = lqr.TruncatedLQRConfig(**_LQR_HYPERPARAMETERS)
    model = truncated_lqr.TruncatedLQR(None, 2, 2, hyperparameters=given)
    from_dict = truncated_lqr.TruncatedLQR(
        None, 2, 2, hyperparameters=_LQR_HYPERPARAMETERS
    )
    assert model.hyperparameters == from_dict.hyperparameters
    assert model.hyperparameters is not given
    # pylint: disable-next=protected-access
    assert model._lds_hyperparameters() == from_dict._lds_hyperparameters()


def test_another_config_raises():
    with pytest.raises(errors.InvalidArgumentTypeError, match="TruncatedLQRConfig"):
        truncated_lqr.TruncatedLQR(None, 2, 2, hyperparameters=linear.LassoConfig())

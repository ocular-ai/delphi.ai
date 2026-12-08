# Author: pstefanou12@
"""
Truncated Linear Quadratic Regulator (LQR) algorithm.

Three phase algorithm that removes bias from the case when there is
truncation bias in a LQR dynamical system.
"""

from collections.abc import Callable
import logging
from typing import Optional, Protocol

from cox.store import Store
import numpy as np
import torch as ch

from delphi.base import errors
from delphi.configs import base
from delphi.configs.stats.truncated import lqr, regression
from delphi.sampling import rng
from delphi.stats import linear_model
from delphi.stats.truncated import truncated_linear_regression
from delphi.utils import helpers

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class DataGenerator(Protocol):  # pylint: disable=too-few-public-methods
    """A truncated system ``x_{t+1} = x_t A + u_t B + w_t``, over row vectors.

    Attributes:
        noise_var: The covariance of ``w_t``.
    """

    noise_var: ch.Tensor

    def __call__(
        self, x_t: ch.Tensor, u_t: ch.Tensor
    ) -> Optional[tuple[ch.Tensor, ch.Tensor]]:
        """Return ``(x_{t+1}, u_t)``, or None if the set truncates x_{t+1}.

        None ends the trajectory.
        """


class TruncatedLQR:  # pylint: disable=too-many-instance-attributes
    """Three-phase algorithm that removes truncation bias in a LQR dynamical system."""

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        gen_data: DataGenerator,
        d: int,  # pylint: disable=invalid-name
        m: int,  # pylint: disable=invalid-name
        rand_seed: Optional[int] = None,
        *,
        hyperparameters: base.Hyperparameters = None,
        generator: Optional[ch.Generator] = None,
    ):
        """Initialize TruncatedLQR.

        Args:
            gen_data (Callable): data-generating function for the dynamical system
            d (int): state dimension of matrix A
            m (int): input dimension of matrix B; must satisfy m >= d
            rand_seed: Deprecated; pass generator instead.
            hyperparameters: overrides of TruncatedLQRConfig, as a mapping or
                a config
            generator: The source of the regressions' randomness; None draws
                from torch's default generator.
        """
        self.hyperparameters = base.resolve(lqr.TruncatedLQRConfig, hyperparameters)
        assert m >= d, f"m must be greater than or equal to d; d: {d} and m: {m}"
        assert (
            self.hyperparameters.target_thickness != float("inf")
            or self.hyperparameters.num_traj_phase_one != float("inf")
            or self.hyperparameters.T_phase_one != float("inf")
        ), (
            "all stopping conditions are inf, need to provide at least one stopping "
            "variable: (T, num_traj, target_thickness), that isn't infinity"
        )
        assert (
            self.hyperparameters.target_thickness != float("inf")
            or self.hyperparameters.num_traj_phase_two != float("inf")
            or self.hyperparameters.T_phase_two != float("inf")
        ), (
            "all stopping conditions are inf, need to provide at least one stopping "
            "variable: (T, num_traj, target_thickness), that isn't infinity"
        )
        assert (
            self.hyperparameters.target_thickness != float("inf")
            or self.hyperparameters.num_traj_gen_samples_B != float("inf")
            or self.hyperparameters.T_gen_samples_B != float("inf")
        ), (
            "all stopping conditions are inf, need to provide at least one stopping "
            "variable: (T, num_traj, target_thickness), that isn't infinity"
        )
        assert (
            self.hyperparameters.target_thickness != float("inf")
            or self.hyperparameters.num_traj_gen_samples_A != float("inf")
            or self.hyperparameters.T_gen_samples_A != float("inf")
        ), (
            "all stopping conditions are inf, need to provide at least one stopping "
            "variable: (T, num_traj, target_thickness), that isn't infinity"
        )

        self.gen_data = gen_data
        self.d, self.m = d, m  # pylint: disable=invalid-name
        self.generator = rng.from_rand_seed(rand_seed, generator)

        self.c = (self.hyperparameters.R - 3 * (self.m**0.5)) / self.hyperparameters.U_B  # pylint: disable=invalid-name
        logger.info("c: %s", self.c)

    def _lds_hyperparameters(self) -> dict:
        """Return the settings to hand to each phase's regression.

        Returns:
            The explicitly-set hyperparameters that the dynamical-system
            config also declares.
        """
        # exclude_unset, and the field filter, keep this config's generic
        # defaults from overriding the dynamical-system ones, which differ
        # deliberately: shuffle is False and constant is True there.
        settings = self.hyperparameters.model_dump(exclude_unset=True)
        fields = set(regression.TruncatedLinearDynamicalSystemConfig.model_fields)
        return {key: value for key, value in settings.items() if key in fields}

    def _budgeted_generator(
        self, collection: str
    ) -> Callable[[ch.Tensor, ch.Tensor], Optional[tuple[ch.Tensor, ch.Tensor]]]:
        """Return gen_data, limited to max_generator_calls calls.

        Args:
            collection: The method collecting, named in the error.
        """
        budget = self.hyperparameters.max_generator_calls
        calls = 0

        def step(x_t, u_t):
            nonlocal calls
            if calls == budget:
                raise errors.SamplingBudgetExceeded(
                    f"{collection} called gen_data {budget} times without "
                    "reaching its T_*, num_traj_* or target_thickness budget. "
                    "Raise max_generator_calls, or lower those budgets."
                )
            calls += 1
            return self.gen_data(x_t, u_t=u_t)

        return step

    def _collecting(self, rows: int, budget: int, covariate_matrix: ch.Tensor) -> bool:
        """Return whether a collection is below its step and thickness budgets."""
        return (
            rows < budget
            and helpers.calc_thickness(covariate_matrix)
            < self.hyperparameters.target_thickness
        )

    def fit(self):
        """Run all three phases of the truncated LQR algorithm."""
        self.run_phase_one()
        self.run_phase_two()
        self.run_warm_phase()

    def run_phase_one(self, store: Store = None):
        """
        Cold start phase 1. Initial estimation for A.

        Args:
          store: cox.store.Store for logging
        Returns:
          ols estimate, initial estimation with plevrakis, and
          number of trajectories taken
        """
        logger.info("begin cold start phase one...")
        step = self._budgeted_generator("run_phase_one")
        num_trajectories = 1
        x_t = ch.zeros((1, self.d))
        X, Y, U = ch.tensor([]), ch.tensor([]), ch.tensor([])  # pylint: disable=invalid-name
        covariate_matrix = ch.zeros([self.d, self.d])

        while (
            num_trajectories < self.hyperparameters.num_traj_phase_one
            and X.size(0) < self.hyperparameters.T_phase_one
            and helpers.calc_thickness(covariate_matrix)
            < self.hyperparameters.target_thickness
        ):
            sample = step(x_t, ch.zeros((1, self.m)))
            if sample is not None:
                y_t, u_t = sample
                X, Y, U = ch.cat((X, x_t)), ch.cat((Y, y_t)), ch.cat((U, u_t))
                covariate_matrix += x_t.T @ x_t
                x_t = y_t
            else:
                x_t = ch.zeros((1, self.d))
                num_trajectories += 1

            if X.size(0) % 100 == 0:
                logger.info("total number of samples: %s", X.size(0))

        self.trunc_lds_phase_one = (
            truncated_linear_regression.TruncatedLinearRegression(  # pylint: disable=attribute-defined-outside-init
                self.hyperparameters.phi,
                self.hyperparameters.alpha,
                noise_var=self.gen_data.noise_var,
                dependent=True,
                fit_intercept=False,
                generator=self.generator,
                hyperparameters=self._lds_hyperparameters(),
            )
        )
        self.trunc_lds_phase_one.fit(X, Y)
        self.A_hat_ = linear_model.require_fitted(
            self.trunc_lds_phase_one.coef_, "coef_"
        ).T

    def run_phase_two(self, store: Store = None):
        """
        Cold start phase 2. Initial estimation for B.

        Args:
          store: cox.store.Store for logging
        """
        logger.info("begin cold start phase two...")
        step = self._budgeted_generator("run_phase_two")
        total_samples, index = 0, 0
        xt, id_ = ch.zeros([1, self.d]), ch.eye(self.m)
        U, Y = ch.tensor([]), ch.tensor([])  # pylint: disable=invalid-name
        covariate_matrix = ch.zeros([self.m, self.m])

        while (
            total_samples < self.hyperparameters.num_traj_phase_two
            and U.size(0) < self.hyperparameters.T_phase_two
            and helpers.calc_thickness(covariate_matrix)
            < self.hyperparameters.target_thickness
        ):
            u = (self.c * id_[index])[None, ...]
            sample = step(xt, u)

            total_samples += 1
            if sample is not None:
                y, u = sample
                index = (index + 1) % self.m
                U, Y = ch.cat([U, u]), ch.cat([Y, y])
                covariate_matrix += u.T @ u

            if U.size(0) % 100 == 0:
                logger.info("total number of samples: %s", U.size(0))

        self.trunc_lds_phase_two = (
            truncated_linear_regression.TruncatedLinearRegression(  # pylint: disable=attribute-defined-outside-init
                self.hyperparameters.phi,
                self.hyperparameters.alpha,
                noise_var=self.gen_data.noise_var,
                dependent=True,
                fit_intercept=False,
                generator=self.generator,
                hyperparameters=self._lds_hyperparameters(),
            )
        )
        self.trunc_lds_phase_two.fit(U, Y)
        self.B_hat_ = linear_model.require_fitted(
            self.trunc_lds_phase_two.coef_, "coef_"
        ).T

    def find_max(self, mat_list, eps):
        """
        Find the matrix most eps-close to the others.

        L is a list of equal-size numpy 2d arrays.
        We find one that is most eps-close to the others.
        If each of them has 2/3 prob to be eps/2 close to true value,
        then that one has high prob to get eps close.

        Args:
          mat_list: list of equal-size numpy 2d arrays
          eps: epsilon threshold for spectral norm closeness
        Returns:
          the matrix with the most neighbors within eps distance
        """
        max_count = -1
        output = None
        for mat in mat_list:
            counter = 0
            for mat2 in mat_list:
                if helpers.calc_spectral_norm(mat - mat2) < eps:
                    counter += 1
                if counter > max_count:
                    output = mat
                    max_count = counter
        return output

    @staticmethod
    def calculate_u_t_one(a, b, x):  # pylint: disable=invalid-name
        """Calculate control input for phase one stabilization."""
        return (-b @ ch.linalg.inv(b.T @ b) @ a.T @ x.T).T  # pylint: disable=not-callable

    def generate_samples_B(self):  # pylint: disable=invalid-name,too-many-locals
        """Generate samples focused on estimating matrix B.

        Returns:
            The states, inputs and next states, as (X, U, Y).

        Raises:
            errors.SamplingBudgetExceeded: If gen_data is called
                max_generator_calls times before a stopping rule holds.
        """
        logger.info("begin b focused part...")
        step = self._budgeted_generator("generate_samples_B")
        budget = self.hyperparameters.T_gen_samples_B
        traj, index = 0, 0
        X, Y, U = ch.zeros([0, self.d]), ch.zeros([0, self.d]), ch.zeros([0, self.m])  # pylint: disable=invalid-name
        id_ = ch.eye(self.m)
        covariate_matrix = ch.zeros([self.d + self.m, self.d + self.m])

        while traj < self.hyperparameters.num_traj_gen_samples_B and self._collecting(
            X.size(0), budget, covariate_matrix
        ):
            traj += 1
            xt = ch.zeros((1, self.d))
            responsive = True
            while responsive and self._collecting(X.size(0), budget, covariate_matrix):
                sample = step(xt, (self.hyperparameters.gamma * id_[index])[None, ...])
                if sample is None:
                    break
                yt, ut = sample
                X, Y, U = ch.cat((X, xt)), ch.cat((Y, yt)), ch.cat((U, ut))
                xu = ch.cat([xt, ut], dim=1)
                covariate_matrix += xu.T @ xu
                xt = yt
                index = (index + 1) % self.m
                while self._collecting(X.size(0), budget, covariate_matrix):
                    sample = step(
                        xt, self.calculate_u_t_one(self.A_hat_, self.B_hat_, xt)
                    )
                    if sample is None:
                        responsive = False
                        break
                    yt, ut = sample
                    X, Y, U = ch.cat((X, xt)), ch.cat((Y, yt)), ch.cat((U, ut))
                    xu = ch.cat([xt, ut], dim=1)
                    covariate_matrix += xu.T @ xu
                    xt = yt
                    if yt.norm() <= 2 * np.sqrt(self.d):
                        break
            logger.info(
                "number of trajectories: %s; number of samples collected: %s",
                traj,
                X.size(0),
            )
        return X, U, Y

    @staticmethod
    def calculate_u_t_two(_a, b, gamma_e_i):  # pylint: disable=invalid-name
        """Calculate control input for phase two B estimation."""
        return (b @ ch.linalg.inv(b.T @ b) @ gamma_e_i)[None, ...]  # pylint: disable=not-callable

    @staticmethod
    def calculate_u_t_three(a, b, x):  # pylint: disable=invalid-name
        """Calculate control input for phase three stabilization."""
        return (-b @ ch.linalg.inv(b.T @ b) @ a.T @ x.T).T  # pylint: disable=not-callable

    def generate_samples_A(self):  # pylint: disable=invalid-name,too-many-locals
        """Generate samples focused on estimating matrix A.

        Returns:
            The states, inputs and next states, as (X, U, Y).

        Raises:
            errors.SamplingBudgetExceeded: If gen_data is called
                max_generator_calls times before a stopping rule holds.
        """
        logger.info("begin a focused part...")
        step = self._budgeted_generator("generate_samples_A")
        budget = self.hyperparameters.T_gen_samples_A
        traj, index = 0, 0
        X, Y, U = ch.zeros([0, self.d]), ch.zeros([0, self.d]), ch.zeros([0, self.m])  # pylint: disable=invalid-name
        id_ = ch.eye(self.d)
        covariate_matrix = ch.zeros([self.d + self.m, self.d + self.m])

        while traj < self.hyperparameters.num_traj_gen_samples_A and self._collecting(
            X.size(0), budget, covariate_matrix
        ):
            xt = ch.zeros(1, self.d)
            traj += 1
            responsive = True
            while responsive and self._collecting(X.size(0), budget, covariate_matrix):
                ut = self.calculate_u_t_two(
                    self.A_hat_, self.B_hat_, self.hyperparameters.gamma * id_[index]
                )
                sample = step(xt, ut)
                if sample is None:
                    break
                xt = sample[0]
                sample = step(xt, ch.zeros(ut.size()))
                if sample is None:
                    break
                yt, ut = sample
                X, Y, U = ch.cat((X, xt)), ch.cat((Y, yt)), ch.cat((U, ut))
                xu = ch.cat([xt, ut], dim=1)
                covariate_matrix += xu.T @ xu
                xt = yt
                index = (index + 1) % self.d
                while self._collecting(X.size(0), budget, covariate_matrix):
                    sample = step(
                        xt, self.calculate_u_t_three(self.A_hat_, self.B_hat_, xt)
                    )
                    if sample is None:
                        responsive = False
                        break
                    yt, ut = sample
                    X, Y, U = ch.cat((X, xt)), ch.cat((Y, yt)), ch.cat((U, ut))
                    xu = ch.cat([xt, ut], dim=1)
                    covariate_matrix += xu.T @ xu
                    xt = yt
                    if yt.norm() <= self.hyperparameters.R + 3 * np.sqrt(self.d):
                        break
            logger.info(
                "number of trajectories: %s; number of samples collected: %s",
                traj,
                X.size(0),
            )
        return X, U, Y

    def run_warm_phase(self, store: Store = None) -> None:
        """Run the warm start phase of the algorithm."""
        logger.info("begin warm start...")
        repeat = (
            int(-2 * np.log2(self.hyperparameters.delta))
            if self.hyperparameters.repeat is None
            else self.hyperparameters.repeat
        )

        assert repeat >= 1, (
            f"repeat must be greater than or equal to 1; repeat: {repeat}"
        )

        A_results, B_results = ch.tensor([]), ch.tensor([])  # pylint: disable=invalid-name

        coef_concat = ch.cat([self.A_hat_, self.B_hat_])
        for _ in range(repeat):
            Xu, Uu, Yu = self.generate_samples_B()  # pylint: disable=invalid-name
            Xx, Ux, Yx = self.generate_samples_A()  # pylint: disable=invalid-name

            XU_concat = ch.cat([Xu, Uu], dim=1)  # pylint: disable=invalid-name
            XX_concat = ch.cat([Xx, Ux], dim=1)  # pylint: disable=invalid-name
            feat_concat = ch.cat([XU_concat, XX_concat])
            y_concat = ch.cat([Yu, Yx])

            self.trunc_lds_phase_three = (
                truncated_linear_regression.TruncatedLinearRegression(  # pylint: disable=attribute-defined-outside-init
                    self.hyperparameters.phi,
                    self.hyperparameters.alpha,
                    noise_var=self.gen_data.noise_var,
                    emp_weight=coef_concat,
                    dependent=True,
                    fit_intercept=False,
                    generator=self.generator,
                    hyperparameters=self._lds_hyperparameters(),
                )
            )
            self.trunc_lds_phase_three.fit(feat_concat.detach(), y_concat.detach())

            AB = linear_model.require_fitted(
                self.trunc_lds_phase_three.coef_, "coef_"
            ).T  # pylint: disable=invalid-name
            A_, B_ = AB[: self.d], AB[self.d :]  # pylint: disable=invalid-name

            A_results = ch.cat([A_results, A_[None, ...]])
            B_results = ch.cat([B_results, B_[None, ...]])

        self.A_ = self.find_max(A_results, self.hyperparameters.eps2)
        self.B_ = self.find_max(B_results, self.hyperparameters.eps2)

    @property
    def A_hat_(self):  # pylint: disable=invalid-name
        """Property for A_hat_ attribute."""
        return self._A_hat_

    @A_hat_.setter
    def A_hat_(self, value):  # pylint: disable=invalid-name
        self._A_hat_ = value

    @property
    def B_hat_(self):  # pylint: disable=invalid-name
        """Property for B_hat_ attribute."""
        return self._B_hat_

    @B_hat_.setter
    def B_hat_(self, value):  # pylint: disable=invalid-name
        self._B_hat_ = value

    @property
    def A_(self):  # pylint: disable=invalid-name
        """Property for A_ attribute."""
        return self._A_

    @A_.setter
    def A_(self, value):  # pylint: disable=invalid-name
        self._A_ = value

    @property
    def B_(self):  # pylint: disable=invalid-name
        """Property for B_ attribute."""
        return self._B_

    @B_.setter
    def B_(self, value):  # pylint: disable=invalid-name
        self._B_ = value

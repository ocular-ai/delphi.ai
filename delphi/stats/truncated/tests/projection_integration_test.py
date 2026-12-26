# Author: pstefanou12@
"""Projection and phase behavior across real estimator fits."""

import pytest
import torch as ch

from delphi.base import errors
from delphi.stats.truncated import truncated_linear_regression
from delphi.truncated import oracle


def _fit_regression(projection, noise_var=None):
    model = truncated_linear_regression.TruncatedLinearRegression(
        oracle.Identity(),
        noise_var=noise_var,
        generator=ch.Generator().manual_seed(2),
        hyperparameters={
            "projection_set": projection,
            "iterations": 2,
            "epochs": None,
            "newton_steps": 0,
            "optimizer": {"name": "sgd", "scheduler": None},
            "num_samples": 40,
            "min_accepted": 10,
        },
    )
    x = ch.linspace(-1.0, 1.0, 80)[:, None]
    y = x + ch.randn(80, 1, generator=ch.Generator().manual_seed(2))
    return model.fit(x, y)


@pytest.mark.parametrize(("variance", "rows"), [(1.0, 2), (None, 3)])
def test_regression_projects_the_initial_weight_and_each_update(variance, rows):
    shapes = []

    def project(weight):
        shapes.append(weight.shape)
        return weight

    model = _fit_regression(project, variance)
    assert model.procedure.final.updates == {"optimizer": 2}
    assert shapes == [(rows, 1)] * 3


def test_custom_regression_projection_cannot_zero_learned_precision():
    with pytest.raises(errors.EstimationError, match="positive precision"):
        _fit_regression(ch.zeros_like)

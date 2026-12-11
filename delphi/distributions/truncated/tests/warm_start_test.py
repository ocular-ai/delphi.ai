# Author: pstefanou12@
"""Tests for refining the initialization to the untruncated MLE."""

import torch as ch
import torch.distributions

from delphi.datasets import synthetic
from delphi.distributions.truncated import truncated_beta, truncated_chi2
from delphi.probability.exponential_family import beta


def _phi(z):
    return z[:, 0] > 0.3


def _sample():
    ch.manual_seed(0)
    target = torch.distributions.Beta(ch.tensor([2.0]), ch.tensor([5.0]))
    return synthetic.sample_truncated(target, _phi, 10000)


def _untruncated_log_likelihood(theta, sample):
    concentration1, concentration0 = beta.Beta.to_canonical(theta)
    return torch.distributions.Beta(concentration1, concentration0).log_prob(
        sample.samples
    )


def test_raises_the_untruncated_likelihood():
    sample = _sample()
    cold = truncated_beta.TruncatedBeta(
        _phi, sample.alpha, hyperparameters={"iterations": 1}
    )
    warm = truncated_beta.TruncatedBeta(
        _phi,
        sample.alpha,
        hyperparameters={"iterations": 1, "warm_start_iterations": 1000},
    )
    cold.fit(sample.samples)
    warm.fit(sample.samples)
    assert (
        _untruncated_log_likelihood(warm.emp_theta, sample).mean()
        > _untruncated_log_likelihood(cold.emp_theta, sample).mean()
    )


def test_leaves_the_truncation_and_settings_alone():
    sample = _sample()
    model = truncated_beta.TruncatedBeta(
        _phi,
        sample.alpha,
        hyperparameters={"iterations": 1, "warm_start_iterations": 1000},
    )
    model.fit(sample.samples)
    assert model.phi is _phi
    assert model.criterion_params[0] is _phi
    assert model.hyperparameters.iterations == 1
    assert model.procedure.warm_start.iterations == 1000


def test_families_without_a_closed_form_warm_start_by_default():
    model = truncated_chi2.TruncatedChi2(_phi)
    assert model.hyperparameters.warm_start_iterations == 1000
    sample = _sample()
    off = truncated_chi2.TruncatedChi2(
        _phi,
        sample.alpha,
        hyperparameters={"iterations": 1, "warm_start_iterations": None},
    )
    assert off.fit(sample.samples).procedure.warm_start is None

# Author: pstefanou12@
"""Tests for delphi.probability.truncated.normal."""

import math

import pytest
import torch as ch

from delphi.base import errors
from delphi.configs.sampling import inverse_transform
from delphi.probability.truncated import normal, truncated

# Natural parameter of a standard normal: [-1 / (2 variance), loc / variance].
_STANDARD = ch.tensor([-0.5, 0.0])


def _half_normal():
    return normal.Normal(
        _STANDARD,
        sampler=truncated.Sampler.INVERSE_TRANSFORM,
        hyperparameters={"lower": 0.0},
    )


def test_rejection_draws_lie_in_the_set_and_estimate_the_mass():
    ch.manual_seed(0)
    conditioned = normal.Normal(_STANDARD, lambda z: z > 1.0)
    assert conditioned.mass is None
    samples = conditioned.sample((2000,))
    assert bool((samples > 1.0).all())
    # P(z > 1) under a standard normal.
    assert conditioned.mass == pytest.approx(0.1587, abs=0.02)


def test_inverse_transform_samples_its_box_exactly():
    ch.manual_seed(0)
    conditioned = _half_normal()
    assert conditioned.mass == 0.5
    samples = conditioned.sample((50000,))
    assert bool((samples >= 0.0).all())
    # The half-normal's mean is sqrt(2 / pi).
    assert float(samples.mean()) == pytest.approx(math.sqrt(2 / math.pi), abs=0.01)


def test_sample_shape_is_kept():
    ch.manual_seed(0)
    assert _half_normal().sample((4, 5)).shape == (4, 5)
    rejected = normal.Normal(_STANDARD, lambda z: z > 0.0).sample((4, 5))
    assert rejected.shape == (4, 5)


def test_log_prob_renormalizes_inside_the_set():
    value = ch.tensor([[-1.0], [0.5]])
    log_prob = _half_normal().log_prob(value)
    # The half-normal density is twice the normal's on [0, inf).
    expected = math.log(2.0) - 0.5 * 0.25 - 0.5 * math.log(2 * math.pi)
    assert float(log_prob[0]) == -math.inf
    assert float(log_prob[1]) == pytest.approx(expected, rel=1e-5)


def test_log_prob_estimates_an_unknown_mass_first():
    ch.manual_seed(0)
    conditioned = normal.Normal(_STANDARD, lambda z: z > 0.0)
    conditioned.log_prob(ch.tensor([[0.5]]))
    assert conditioned.mass == pytest.approx(0.5, abs=0.02)


def test_hyperparameters_reach_the_rejection_sampler():
    conditioned = normal.Normal(
        _STANDARD, lambda z: z > 3.0, hyperparameters={"min_acceptance": 1e-2}
    )
    with pytest.raises(errors.SamplingBudgetExceeded):
        conditioned.sample((500,))


def test_rejection_needs_phi():
    with pytest.raises(ValueError, match="needs phi"):
        normal.Normal(_STANDARD)


def test_an_unknown_sampler_raises():
    with pytest.raises(ValueError, match="mcmc"):
        normal.Normal(_STANDARD, lambda z: z > 0.0, sampler="mcmc")


def test_a_sampler_config_instance_is_copied():
    given = inverse_transform.InverseTransformSamplingConfig(lower=0.0)
    truncated_normal = normal.Normal(
        _STANDARD, sampler="inverse_transform", hyperparameters=given
    )
    assert truncated_normal.hyperparameters == given
    assert truncated_normal.hyperparameters is not given
    assert truncated_normal.mass == _half_normal().mass


def test_the_other_samplers_config_raises():
    with pytest.raises(
        errors.InvalidArgumentTypeError, match="RejectionSamplingConfig"
    ):
        normal.Normal(
            _STANDARD,
            lambda z: z > 0.0,
            hyperparameters=inverse_transform.InverseTransformSamplingConfig(),
        )


def test_a_sampler_may_be_named_by_its_value():
    truncated_normal = normal.Normal(
        _STANDARD, sampler="inverse_transform", hyperparameters={"lower": 0.0}
    )
    assert truncated_normal.sampler is truncated.Sampler.INVERSE_TRANSFORM


@pytest.mark.parametrize("sampler", list(truncated.Sampler))
def test_a_generator_repeats_the_draws_and_leaves_the_global_rng(sampler):
    def draws(seed: int) -> ch.Tensor:
        return normal.Normal(
            _STANDARD,
            lambda z: z > 0.0,
            sampler=sampler,
            hyperparameters=(
                {"lower": 0.0} if sampler == truncated.Sampler.INVERSE_TRANSFORM else {}
            ),
            generator=ch.Generator().manual_seed(seed),
        ).sample((500,))

    state = ch.random.get_rng_state()
    assert ch.equal(draws(0), draws(0))
    assert not ch.equal(draws(0), draws(1))
    assert ch.equal(state, ch.random.get_rng_state())

# Author: pstefanou12@
"""Tests for ConstrainedRegressionSet."""

# pylint: disable=protected-access

from collections.abc import Callable
import math

import pytest
import torch as ch
import torch.distributions

from delphi.base import errors
from delphi.configs.pu_learning import (
    constrained_regression_set as constrained_regression_set_configs,
)
from delphi.configs.stats import linear
from delphi.pu_learning import constrained_regression_set
from delphi.sampling import rejection
from delphi.torchnomials import hermite


def _normal(shift=(0.0, 0.0), scale: float = 1.0) -> torch.distributions.Distribution:
    loc = ch.tensor(shift, dtype=ch.float64)
    return torch.distributions.Independent(
        torch.distributions.Normal(loc, ch.full((2,), scale, dtype=ch.float64)), 1
    )


def _uniform(half_width: float) -> torch.distributions.Distribution:
    box = ch.full((2,), half_width, dtype=ch.float64)
    uniform = torch.distributions.Uniform(-box, box)
    return torch.distributions.Independent(uniform, 1)


def _standard(count: int) -> ch.Tensor:
    return _normal().sample((count,))


def _half_plane(x: ch.Tensor) -> ch.Tensor:
    return x[:, 0] + 0.5 * x[:, 1] >= 0.3


def _disc(x: ch.Tensor) -> ch.Tensor:
    return (x - ch.tensor([0.5, 0.0], dtype=x.dtype)).norm(dim=1) <= 1.0


def _in_box(count: int) -> ch.Tensor:
    """Draw N(0, I) restricted to the box [-1, 1]^2."""
    draws = _normal().sample((4 * count,))
    return draws[(draws.abs() <= 1.0).all(1)][:count]


def _learn(
    truth: Callable[[int], ch.Tensor],
    phi: Callable[[ch.Tensor], ch.Tensor],
    references,
    *,
    degree: int = 4,
    seed: int = 0,
    hyperparameters=None,
) -> tuple[constrained_regression_set.ConstrainedRegressionSet, float]:
    """Learn the set from 5000 positives; return it and its error under truth."""
    ch.manual_seed(seed)
    population = truth(100000)
    positive = population[phi(population)][:5000]
    learner = constrained_regression_set.ConstrainedRegressionSet(
        hermite.Hermite(degree, 2, prob=True, norm=True),
        hyperparameters=hyperparameters,
    ).fit(positive, references)
    fresh = truth(200000)
    return learner, float((learner(fresh) != phi(fresh)).double().mean())


def test_learned_set_keeps_the_positives():
    rho = 1e-4
    learner, _ = _learn(_standard, _disc, [_normal()], hyperparameters={"rho": rho})
    assert learner.coverage_ >= 1.0 - learner.rounds_[0] * math.sqrt(rho)


# Worst errors over seeds 0 to 2: disc 0.0017, half plane 0.0016, and disc
# against a reference shifted by 0.2 and widened by 1.15, 0.0024.
@pytest.mark.parametrize(
    "phi,reference,tolerance",
    [
        (_disc, _normal(), 0.004),
        (_half_plane, _normal(), 0.004),
        (_disc, _normal((0.2, 0.2), 1.15), 0.005),
    ],
    ids=["disc", "half_plane", "disc_misspecified"],
)
def test_learns_a_gaussian_set(phi, reference, tolerance):
    _, error = _learn(_standard, phi, [reference])
    assert error <= tolerance


def test_rounds_carve_a_reference_with_larger_support():
    # Their Figure 2: the truth lives on [-1, 1]^2, the reference on [-2, 2]^2.
    # Over seeds 0 to 2 the first round errs on 0.106 to 0.120 and the
    # intersection on 0.009 to 0.042. At rho = 1e-4 both sit near 0.045.
    learner, error = _learn(
        _in_box,
        _half_plane,
        [_uniform(2.0)],
        hyperparameters={"rho": 1e-3},
    )
    fresh = _in_box(200000)
    first_error = float(
        (learner.hypotheses_[0][0](fresh) != _half_plane(fresh)).double().mean()
    )
    assert learner.rounds_[0] > 1
    assert error <= 0.08
    assert first_error >= error + 0.05


def test_a_list_with_a_wrong_reference_learns_the_set():
    wrong = _normal((3.0, 0.0), 0.5)
    learner, error = _learn(_standard, _disc, [wrong, _normal()])
    # Worst over seeds 0 to 2: 0.0018.
    assert error <= 0.004
    assert len(learner.reference_mass_) == 2


def test_reference_mass_estimates_the_set_mass():
    learner, _ = _learn(_standard, _disc, [_normal()])
    truth = float(_disc(_normal().sample((200000,))).double().mean())
    # Worst over seeds 0 to 2: 0.0034.
    assert abs(learner.reference_mass_[0] - truth) < 0.007


def test_membership_before_fit_raises():
    learner = constrained_regression_set.ConstrainedRegressionSet(hermite.Hermite(2, 2))
    with pytest.raises(RuntimeError, match="fit"):
        learner(ch.zeros(3, 2))


@pytest.mark.parametrize(
    "positive,reference,match",
    [
        (ch.zeros(5), [_uniform(1.0)], "shaped"),
        (ch.zeros(5, 2), [], "empty"),
        (ch.zeros(1, 2), [_uniform(1.0), _uniform(2.0)], "holdout"),
    ],
    ids=["shape", "empty_list", "no_training_positives"],
)
def test_bad_inputs_raise(positive, reference, match):
    learner = constrained_regression_set.ConstrainedRegressionSet(hermite.Hermite(2, 2))
    with pytest.raises(ValueError, match=match):
        learner.fit(positive, reference)


def _seeded_learner(seed: int) -> constrained_regression_set.ConstrainedRegressionSet:
    return constrained_regression_set.ConstrainedRegressionSet(
        hermite.Hermite(2, 2, prob=True, norm=True),
        hyperparameters={"rounds": 1, "evaluation_samples": 2000},
        generator=ch.Generator().manual_seed(seed),
    )


def test_a_generator_repeats_the_fit_and_leaves_the_global_rng():
    positive = _standard(4000)
    positive = positive[_disc(positive)][:1000]
    references = [_normal(), _normal((0.2, 0.0))]
    state = ch.random.get_rng_state()
    first = _seeded_learner(0).fit(positive, references)
    second = _seeded_learner(0).fit(positive, references)
    assert ch.equal(state, ch.random.get_rng_state())
    assert first.reference_mass_ == second.reference_mass_
    assert first.coverage_ == second.coverage_


def test_repetitions_draw_fresh_references(monkeypatch):
    references = []
    fit_set = constrained_regression_set.ConstrainedRegressionSet._fit_set

    def record(self, positive, reference):
        references.append(reference)
        return fit_set(self, positive, reference)

    monkeypatch.setattr(
        constrained_regression_set.ConstrainedRegressionSet, "_fit_set", record
    )
    positive = _standard(4000)
    constrained_regression_set.ConstrainedRegressionSet(
        hermite.Hermite(2, 2, prob=True, norm=True),
        hyperparameters={"rounds": 1, "repetitions": 3, "reference_samples": 500},
    ).fit(positive[_disc(positive)][:500], [_normal()])
    assert len(references) == 3
    # Each fit once reseeded the global RNG, so the second and third matched.
    assert not ch.equal(references[1], references[2])


_REJECTION_SAMPLE = rejection.rejection_sample


def _boosting_draws(monkeypatch, seed: int):
    """Fit two boosting rounds; return the reference batches and the sets."""
    draws = []

    def record(*args, **kwargs):
        batch = _REJECTION_SAMPLE(*args, **kwargs)
        draws.append(batch[0][:300])
        return batch

    monkeypatch.setattr(rejection, "rejection_sample", record)
    ch.manual_seed(0)
    positive = _standard(4000)
    learner = constrained_regression_set.ConstrainedRegressionSet(
        hermite.Hermite(2, 2, prob=True, norm=True),
        hyperparameters={
            "rounds": 2,
            "gamma": 1e-6,
            "repetitions": 2,
            "reference_samples": 300,
            "evaluation_samples": 300,
        },
        generator=ch.Generator().manual_seed(seed),
    ).fit(positive[_disc(positive)][:300], [_normal()])
    assert learner.rounds_ == (2,)
    return draws, learner.hypotheses_[0]


def test_boosting_rounds_draw_distinct_batches(monkeypatch):
    draws, _ = _boosting_draws(monkeypatch, 0)
    # Two rounds of two candidate batches and one selection batch.
    assert len(draws) == 6
    for i, first in enumerate(draws):
        for second in draws[i + 1 :]:
            assert not ch.equal(first, second)


def test_a_generator_seed_repeats_every_draw_and_set(monkeypatch):
    first_draws, first_sets = _boosting_draws(monkeypatch, 0)
    second_draws, second_sets = _boosting_draws(monkeypatch, 0)
    assert all(map(ch.equal, first_draws, second_draws))
    # The solver draws nothing; repeats differ only by BLAS rounding.
    for first, second in zip(first_sets, second_sets, strict=True):
        ch.testing.assert_close(
            first.polynomial.coefficients,
            second.polynomial.coefficients,
            rtol=0.0,
            atol=1e-12,
        )


def test_a_config_instance_fits_like_its_dict_and_stays_unchanged():
    overrides = {"rounds": 1, "evaluation_samples": 2000}
    given = constrained_regression_set_configs.ConstrainedRegressionSetConfig(
        **overrides
    )

    def fit(hyperparameters) -> constrained_regression_set.ConstrainedRegressionSet:
        ch.manual_seed(0)
        positive = _standard(2000)
        return constrained_regression_set.ConstrainedRegressionSet(
            hermite.Hermite(2, 2, prob=True, norm=True),
            hyperparameters=hyperparameters,
        ).fit(positive[_disc(positive)], [_normal()])

    from_instance = fit(given)
    assert from_instance.hyperparameters == given
    assert from_instance.reference_mass_ == fit(overrides).reference_mass_
    assert given == constrained_regression_set_configs.ConstrainedRegressionSetConfig(
        **overrides
    )


def test_another_config_raises_at_construction():
    with pytest.raises(
        errors.InvalidArgumentTypeError, match="ConstrainedRegressionSetConfig"
    ):
        constrained_regression_set.ConstrainedRegressionSet(
            hermite.Hermite(2, 2), hyperparameters=linear.LassoConfig()
        )

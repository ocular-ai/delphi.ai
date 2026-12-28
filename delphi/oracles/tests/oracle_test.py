# Author: pstefanou12@
"""Tests for the truncation sets."""

import math

import mpmath
import pytest
import torch as ch
from torch import distributions

from delphi.algorithms import l1_regression
from delphi.base import errors
from delphi.configs.algorithms import l1_regression as l1_regression_configs
from delphi.configs.stats import linear
from delphi.oracles import oracle
from delphi.torchnomials import hermite
from delphi.transformations import standardization


def _half_plane_sample() -> ch.Tensor:
    ch.manual_seed(0)
    population = ch.randn(40000, 2, dtype=ch.float64)
    return population[population[:, 0] > 0.0][:10000]


def _recovered() -> oracle.RecoveredSet:
    sample = _half_plane_sample()
    transform = standardization.Standardization(ch.eye(2, dtype=ch.float64))
    transform.fit(sample)
    return oracle.RecoveredSet(20, transform).fit(sample)


def _truth_in_its_coordinates(recovered: oracle.RecoveredSet):
    # The standard normal, seen through the fitted standardization.
    transform = recovered.transformation
    assert isinstance(transform, standardization.Standardization)
    assert transform.mean is not None
    return distributions.MultivariateNormal(
        -transform.mean, ch.eye(2, dtype=ch.float64)
    )


def test_identity_admits_every_sample():
    assert bool(oracle.Identity()(ch.randn(5, 3)).all())


def test_membership_needs_a_fitted_distribution():
    with pytest.raises(RuntimeError, match="given"):
        _recovered()(ch.zeros(3, 2))


def test_given_needs_a_fit():
    with pytest.raises(RuntimeError, match="fit"):
        oracle.RecoveredSet(4).given(
            distributions.MultivariateNormal(ch.zeros(2), ch.eye(2))
        )


def test_threshold_is_half_the_median_ratio_on_the_samples():
    recovered = _recovered()
    bound = recovered.given(_truth_in_its_coordinates(recovered))
    z = recovered.transform(_half_plane_sample())
    assert bound.threshold == pytest.approx(0.5 * float(bound.ratio(z).median()))
    assert recovered.distribution is None, "given must not change the original"


def test_recovers_a_half_plane_from_its_samples():
    recovered = _recovered()
    bound = recovered.given(_truth_in_its_coordinates(recovered))
    ch.manual_seed(1)
    population = ch.randn(20000, 2, dtype=ch.float64)
    error = float((bound(population) != (population[:, 0] > 0.0)).float().mean())
    assert error <= 0.05


def _threshold_error(phi, degree: int, seed: int = 0) -> float:
    """Fit a threshold to labeled Gaussian points; return its fresh error."""
    generator = ch.Generator().manual_seed(seed)
    points = ch.randn(20000, 2, dtype=ch.float64, generator=generator)
    basis = hermite.Hermite(degree, 2, prob=True, norm=True)
    learned = oracle.PolynomialThreshold(basis).fit(points, phi(points).double())
    fresh = ch.randn(50000, 2, dtype=ch.float64, generator=generator)
    return float((learned(fresh) != phi(fresh)).double().mean())


# Errors measured over seeds 0 to 4: half plane at degree 1, 0.0005 to
# 0.0043; disc at degree 2, 0.0044 to 0.0096; square at degree 6, 0.054 to
# 0.057, the degree's own approximation error.
@pytest.mark.parametrize(
    "phi,degree,tolerance",
    [
        (lambda x: x[:, 0] + x[:, 1] >= 0.5, 1, 0.01),
        (lambda x: x.norm(dim=1) <= 1.2, 2, 0.02),
        (lambda x: (x.abs() <= 1.0).all(1), 6, 0.1),
    ],
    ids=["half_plane", "disc", "square"],
)
def test_threshold_learns_a_set_from_labels(phi, degree, tolerance):
    assert _threshold_error(phi, degree) <= tolerance


def test_threshold_minimizes_the_weighted_error():
    generator = ch.Generator().manual_seed(1)
    points = ch.randn(400, 2, dtype=ch.float64, generator=generator)
    labels = (points[:, 0] > 0.2).double()
    flipped = ch.rand(400, generator=generator, dtype=ch.float64) < 0.2
    labels = ch.where(flipped, 1.0 - labels, labels)
    weights = ch.rand(400, generator=generator, dtype=ch.float64)
    learned = oracle.PolynomialThreshold(
        hermite.Hermite(2, 2, prob=True, norm=True)
    ).fit(points, labels, weights)
    scores = learned.polynomial(points)

    def error(tau: float) -> float:
        predicted = (scores >= tau).double()
        return float((weights * (predicted != labels).double()).sum())

    candidates = [float(s) for s in scores] + [float(scores.max()) + 1.0]
    best = min(error(tau) for tau in candidates)
    assert abs(error(learned.threshold) - best) < 1e-12


def test_threshold_needs_a_fit():
    learned = oracle.PolynomialThreshold(hermite.Hermite(2, 2))
    with pytest.raises(RuntimeError, match="fit"):
        learned(ch.zeros(3, 2))


def test_preconditioning_leaves_the_regression_optimum():
    generator = ch.Generator().manual_seed(2)
    points = ch.randn(2000, 2, dtype=ch.float64, generator=generator)
    labels = (points.norm(dim=1) <= 1.2).double()
    weights = ch.rand(2000, dtype=ch.float64, generator=generator)
    basis = hermite.Hermite(3, 2, prob=True, norm=True)
    learned = oracle.PolynomialThreshold(basis).fit(points, labels, weights)
    direct = l1_regression.L1Regression().fit(basis.basis(points), labels, weights)
    ch.testing.assert_close(learned.polynomial.coefficients, direct.coef_)


def test_a_stalled_regression_warns():
    points = ch.randn(500, 2, dtype=ch.float64, generator=ch.Generator().manual_seed(3))
    learned = oracle.PolynomialThreshold(
        hermite.Hermite(4, 2, prob=True, norm=True), hyperparameters={"iterations": 1}
    )
    with pytest.warns(UserWarning, match="without converging"):
        learned.fit(points, (points[:, 0] > 0).double())


def test_a_threshold_config_instance_fits_like_its_dict_and_stays_unchanged():
    points = ch.randn(400, 2, dtype=ch.float64, generator=ch.Generator().manual_seed(4))
    labels = (points[:, 0] > 0.2).double()
    given = l1_regression_configs.L1RegressionConfig(tolerance=1e-6)

    def fit(hyperparameters) -> oracle.PolynomialThreshold:
        return oracle.PolynomialThreshold(
            hermite.Hermite(2, 2, prob=True, norm=True),
            hyperparameters=hyperparameters,
        ).fit(points, labels)

    from_instance = fit(given)
    from_dict = fit({"tolerance": 1e-6})
    ch.testing.assert_close(
        from_instance.polynomial.coefficients, from_dict.polynomial.coefficients
    )
    assert from_instance.threshold == pytest.approx(from_dict.threshold)
    assert given == l1_regression_configs.L1RegressionConfig(tolerance=1e-6)


def test_a_threshold_rejects_another_config_at_construction():
    with pytest.raises(errors.InvalidArgumentTypeError, match="L1RegressionConfig"):
        oracle.PolynomialThreshold(
            hermite.Hermite(2, 2), hyperparameters=linear.LassoConfig()
        )


_UNION = oracle.Intervals((-math.inf, -3.0), (-1.5, -0.5), (1.0, math.inf))


def _sampled_moments(z: ch.Tensor) -> tuple[ch.Tensor, ch.Tensor, int]:
    """Return the mean and central moments 2 to 4 of draws, and their errors."""
    mean = z.mean()
    powers = ch.stack([(z - mean).pow(k) for k in (1, 2, 3, 4)])
    stats = powers.mean(1)
    errors = powers.std(1) / math.sqrt(z.numel())
    return ch.cat([mean[None], stats[1:]]), errors, z.numel()


def _closed_form(moments: oracle.GaussianMoments) -> ch.Tensor:
    return ch.cat([moments.mean.reshape(1), moments.central.flatten()])


@pytest.mark.parametrize("loc", [0.3, 2.0, -6.0])
def test_interval_moments_match_monte_carlo(loc):
    generator = ch.Generator().manual_seed(0)
    variance = 1.7
    draws = loc + math.sqrt(variance) * ch.randn(
        4_000_000, dtype=ch.float64, generator=generator
    )
    kept = draws[_UNION(draws)]
    moments = _UNION.gaussian_moments(
        ch.tensor([loc], dtype=ch.float64), ch.tensor(variance), 4
    )
    sampled, errors, count = _sampled_moments(kept)
    assert float(moments.log_mass.exp()) == pytest.approx(
        count / draws.numel(), abs=5e-3
    )
    assert (_closed_form(moments) - sampled).abs().le(5.0 * errors + 1e-12).all()


@pytest.mark.parametrize("threshold", [8.0, 30.0])
def test_interval_moments_hold_in_the_far_tail(threshold):
    # Inverse-CDF draws above the threshold, whose mass is far below 1e-15.
    uniform = ch.rand(
        2_000_000, dtype=ch.float64, generator=ch.Generator().manual_seed(1)
    )
    log_tail = ch.special.log_ndtr(ch.tensor(-threshold, dtype=ch.float64))  # pylint: disable=not-callable
    kept = -ch.special.ndtri((uniform.log() + log_tail).exp())  # pylint: disable=not-callable
    moments = oracle.Intervals((threshold, math.inf)).gaussian_moments(
        ch.zeros(1, dtype=ch.float64), ch.ones(1, dtype=ch.float64), 4
    )
    sampled, errors, _ = _sampled_moments(kept)
    assert float(moments.log_mass) == pytest.approx(float(log_tail), rel=1e-12)
    assert (_closed_form(moments) - sampled).abs().le(5.0 * errors).all()


def test_a_narrow_interval_far_out_keeps_its_tiny_variance():
    low, high = 8.0, 8.001
    moments = oracle.Intervals((low, high)).gaussian_moments(
        ch.zeros(1, dtype=ch.float64), ch.ones(1, dtype=ch.float64), 4
    )
    mpmath.mp.dps = 50

    def density(u):
        # The standard normal density over its value at low.
        return mpmath.exp(-((u - low) ** 2) / 2 - low * (u - low))

    mass = mpmath.quad(density, [low, high])
    mean = mpmath.quad(lambda u: u * density(u), [low, high]) / mass
    central = [
        mpmath.quad(lambda u, k=k: (u - mean) ** k * density(u), [low, high]) / mass
        for k in (2, 3, 4)
    ]
    expected = ch.tensor([float(mean), *map(float, central)], dtype=ch.float64)
    assert expected[1] < 1e-7
    ch.testing.assert_close(_closed_form(moments), expected, rtol=1e-7, atol=0.0)


def test_intervals_and_the_equivalent_lambda_agree_as_oracles():
    bounds = [(-math.inf, -3.0), (-1.5, -0.5), (1.0, math.inf)]

    def phi(z):
        kept = ch.zeros_like(z, dtype=ch.bool)
        for low, high in bounds:
            kept |= (z > low) & (z < high)
        return kept

    z = ch.cat(
        [
            4.0 * ch.randn(50, 7, 1),
            ch.tensor([-3.0, -1.5, 1.0]).expand(50, 3)[..., None],
        ],
        1,
    )
    assert ch.equal(oracle.Intervals(*bounds)(z), phi(z))


@pytest.mark.parametrize("bounds", [[(1.0, 1.0)], [(0.0, 2.0), (1.0, 3.0)], []])
def test_intervals_reject_empty_and_overlapping_ones(bounds):
    with pytest.raises(ValueError):
        oracle.Intervals(*bounds)


def test_scaled_moments_are_the_set_s_rescaled():
    scaled = oracle.Scaled(_UNION, 2.0)
    loc = ch.tensor([0.4, -1.0], dtype=ch.float64)
    direct = _UNION.gaussian_moments(2.0 * loc, ch.tensor(4.0 * 1.3), 4)
    rescaled = scaled.gaussian_moments(loc, ch.tensor(1.3), 4)
    ch.testing.assert_close(rescaled.mean, direct.mean / 2.0)
    powers = ch.tensor([4.0, 8.0, 16.0], dtype=ch.float64)[:, None]
    ch.testing.assert_close(rescaled.central, direct.central / powers)
    z = ch.linspace(-3.0, 3.0, 101)
    assert ch.equal(scaled(z), _UNION(2.0 * z))
    assert scaled.has_gaussian_moments
    assert not oracle.Scaled(lambda z: z > 0, 2.0).has_gaussian_moments


def test_a_scaled_set_takes_a_scale_for_each_output():
    scales = ch.tensor([2.0, 0.5], dtype=ch.float64)
    loc = ch.tensor([[0.4, -1.0], [0.1, 0.3], [2.0, 1.0]], dtype=ch.float64)
    variance = ch.tensor([1.3, 0.7], dtype=ch.float64)
    joint = oracle.Scaled(_UNION, scales).gaussian_moments(loc, variance, 4)
    for output in range(2):
        alone = oracle.Scaled(_UNION, float(scales[output])).gaussian_moments(
            loc[:, output], variance[output], 4
        )
        ch.testing.assert_close(joint.mean[:, output], alone.mean)
        ch.testing.assert_close(joint.central[..., output], alone.central)


def test_half_space_and_box_admit_their_points():
    x = ch.tensor([[1.0, 1.0], [-1.0, 0.5], [0.2, 3.0]])
    half_space = oracle.HalfSpace(ch.tensor([1.0, 1.0]), 1.0)
    box = oracle.Box(ch.tensor([-1.0, 0.0]), ch.tensor([1.0, 2.0]))
    assert half_space(x).tolist() == [True, False, True]
    assert box(x).tolist() == [True, True, False]

# delphi

Statistics and machine learning in PyTorch. delphi's largest area is
estimation from **truncated** samples: data where every observation outside
some set is missing entirely, so the sample is a biased view of the
distribution that produced it. Around that it has learning sets from
positive samples, detecting truncation, L1 and constrained regression,
orthogonal polynomials and fitted coordinate changes, each usable on its own.

| Package | What it holds |
|---|---|
| `delphi.distributions` | Fitting truncated distributions, with a known or unknown truncation set |
| `delphi.stats` | Linear models and the Lasso; truncated linear, Lasso, logistic, probit and multinomial logistic regression, and truncated LQR |
| `delphi.probability` | Distributions to sample from: exponential families, and truncated normal and Gumbel |
| `delphi.pu_learning` | Learning a set from positive samples and reference distributions |
| `delphi.detection` | Testing whether a sample was truncated |
| `delphi.algorithms` | L1 (quantile) regression and constrained regression |
| `delphi.torchnomials` | Orthogonal polynomial bases: Hermite, Laguerre, orthonormal under any distribution |
| `delphi.transformations` | Coordinate changes fit to data, such as standardization |
| `delphi.sampling` | Rejection and inverse-transform sampling |
| `delphi.oracle`, `delphi.truncation_set` | Membership oracles, and learning one from samples |
| `delphi.trainer` | The training loop every model runs through |

## Table of Contents

- [Install](#install)
  - [Python through asdf](#python-through-asdf)
- [Truncated Distributions](#truncated-distributions)
  - [Quickstart](#quickstart)
  - [Usage notes](#usage-notes)
  - [Unknown truncation](#unknown-truncation)
  - [Learning the truncation set](#learning-the-truncation-set)
  - [Learning from positive samples](#learning-from-positive-samples)
- [Truncated Regression](#truncated-regression)
  - [Sparse regression](#sparse-regression)
  - [Classification](#classification)
- [Architecture](#architecture)
  - [Ownership](#ownership)
  - [The fit lifecycle](#the-fit-lifecycle)
  - [Stopping rules](#stopping-rules)
  - [Configuration](#configuration)
  - [Results and resume](#results-and-resume)
  - [Custom models](#custom-models)
  - [Models](#models)
  - [Polynomials](#polynomials)
  - [Adding a distribution](#adding-a-distribution)
- [Development](#development)
- [Citing](#citing)
- [License](#license)

## Install

delphi needs Python 3.10 to 3.14. From PyPI:

```bash
pip install delphi-ai
```

The distribution is `delphi-ai`; the package it installs is `delphi`.

To develop delphi, you also need [Poetry](https://python-poetry.org) and
[`just`](https://github.com/casey/just). None of them needs a version
manager, but [asdf](#python-through-asdf) can supply them.

```bash
# Poetry
curl -sSL https://install.python-poetry.org | python3 -

# just, into ~/.local/bin (or: brew install just, cargo install just)
curl --proto '=https' --tlsv1.2 -sSf https://just.systems/install.sh | bash -s -- --to ~/.local/bin
```

Then clone and install delphi:

```bash
git clone https://github.com/ocular-ai/delphi.ai.git
cd delphi.ai
just install    # poetry install --with dev
just hooks      # pre-push hooks running just check
```

### Python through asdf

[asdf](https://asdf-vm.com/guide/getting-started.html) can install the
Python version the repository pins in `.python-version`. Let asdf read that
file by adding this line to `~/.asdfrc`:

```
legacy_version_file = yes
```

Then, in the clone:

```bash
asdf plugin add python
asdf install
```

asdf has plugins for Poetry and just as well (`asdf plugin add poetry`,
`asdf plugin add just`), if you would rather it manage those too.

## Truncated Distributions

Each model is fit by projected stochastic gradient descent on the truncated
negative log-likelihood. All live in `delphi.distributions.truncated`.
Families whose sufficient statistics are strongly correlated on the
truncation set, such as the inverse Gaussian's `x` and `1 / x` or the
two-parameter Gamma's `log x` and `x`, set `precondition`: each step of the
fit multiplies the gradient by the inverse covariance of the sufficient
statistics over the observed sample, the truncated NLL's Hessian at the
truth.

| Model | Module | Example |
|---|---|---|
| `TruncatedMultivariateNormal` | [`truncated_multivariate_normal`](delphi/distributions/truncated/truncated_multivariate_normal.py) | [Quickstart](#quickstart), [Unknown truncation](#unknown-truncation) |
| `TruncatedNormal` | [`truncated_normal`](delphi/distributions/truncated/truncated_normal.py) | |
| `TruncatedNormalKnownVariance` | [`truncated_normal_known_variance`](delphi/distributions/truncated/truncated_normal_known_variance.py) | |
| `TruncatedExponential` | [`truncated_exponential`](delphi/distributions/truncated/truncated_exponential.py) | [Learning the truncation set](#learning-the-truncation-set) |
| `TruncatedPoisson` | [`truncated_poisson`](delphi/distributions/truncated/truncated_poisson.py) | |
| `TruncatedWeibull` | [`truncated_weibull`](delphi/distributions/truncated/truncated_weibull.py) | |
| `TruncatedBooleanProduct` | [`truncated_boolean_product`](delphi/distributions/truncated/truncated_boolean_product.py) | |
| `TruncatedGamma` | [`truncated_gamma`](delphi/distributions/truncated/truncated_gamma.py) | |
| `TruncatedPareto` | [`truncated_pareto`](delphi/distributions/truncated/truncated_pareto.py) | |
| `TruncatedBeta` | [`truncated_beta`](delphi/distributions/truncated/truncated_beta.py) | |
| `TruncatedLogNormal` | [`truncated_log_normal`](delphi/distributions/truncated/truncated_log_normal.py) | |
| `TruncatedBinomial` | [`truncated_binomial`](delphi/distributions/truncated/truncated_binomial.py) | |
| `TruncatedGeometric` | [`truncated_geometric`](delphi/distributions/truncated/truncated_geometric.py) | |
| `TruncatedNegativeBinomial` | [`truncated_negative_binomial`](delphi/distributions/truncated/truncated_negative_binomial.py) | |
| `TruncatedLaplace` | [`truncated_laplace`](delphi/distributions/truncated/truncated_laplace.py) | |
| `TruncatedChi2` | [`truncated_chi2`](delphi/distributions/truncated/truncated_chi2.py) | |
| `TruncatedContinuousBernoulli` | [`truncated_continuous_bernoulli`](delphi/distributions/truncated/truncated_continuous_bernoulli.py) | |
| `TruncatedVonMises` | [`truncated_von_mises`](delphi/distributions/truncated/truncated_von_mises.py) | |
| `TruncatedDirichlet` | [`truncated_dirichlet`](delphi/distributions/truncated/truncated_dirichlet.py) | |
| `TruncatedHalfNormal` | [`truncated_half_normal`](delphi/distributions/truncated/truncated_half_normal.py) | |
| `TruncatedInverseGamma` | [`truncated_inverse_gamma`](delphi/distributions/truncated/truncated_inverse_gamma.py) | |
| `TruncatedMultinomial` | [`truncated_multinomial`](delphi/distributions/truncated/truncated_multinomial.py) | |
| `TruncatedRayleigh` | [`truncated_rayleigh`](delphi/distributions/truncated/truncated_rayleigh.py) | |
| `TruncatedInverseGaussian` | [`truncated_inverse_gaussian`](delphi/distributions/truncated/truncated_inverse_gaussian.py) | |
| `TruncatedGammaUnknownConcentration` | [`truncated_gamma_unknown_concentration`](delphi/distributions/truncated/truncated_gamma_unknown_concentration.py) | |
| `TruncatedWishart` | [`truncated_wishart`](delphi/distributions/truncated/truncated_wishart.py) | |
| `TruncatedMaxwell` | [`truncated_maxwell`](delphi/distributions/truncated/truncated_maxwell.py) | |
| `TruncatedGumbel` | [`truncated_gumbel`](delphi/distributions/truncated/truncated_gumbel.py) | |
| `TruncatedLevy` | [`truncated_levy`](delphi/distributions/truncated/truncated_levy.py) | |
| `TruncatedLogarithmic` | [`truncated_logarithmic`](delphi/distributions/truncated/truncated_logarithmic.py) | |
| `TruncatedBetaPrime` | [`truncated_beta_prime`](delphi/distributions/truncated/truncated_beta_prime.py) | |
| `TruncatedInverseGammaUnknownConcentration` | [`truncated_inverse_gamma_unknown_concentration`](delphi/distributions/truncated/truncated_inverse_gamma_unknown_concentration.py) | |
| `TruncatedInverseWishart` | [`truncated_inverse_wishart`](delphi/distributions/truncated/truncated_inverse_wishart.py) | |

`TruncatedMultivariateNormal` covers every case of the normal: pass `phi`
when the set can be queried, leave it out when it cannot (see
[Unknown truncation](#unknown-truncation)), and pass `covariance_matrix` to
learn only the mean. Without a membership oracle, the one-dimensional normal
has its own models:

| Model | Module | Example |
|---|---|---|
| `UnknownTruncationNormal` | [`unknown_truncated_normal`](delphi/distributions/truncated/unknown_truncated_normal.py) | |
| `UnknownTruncationNormalKnownVariance` | [`unknown_truncated_normal_known_variance`](delphi/distributions/truncated/unknown_truncated_normal_known_variance.py) | |

### Quickstart

A correlated Gaussian, observed only where `x0 + x1 > 1`:

```python
import torch as ch
import torch.distributions

from delphi.distributions.truncated import truncated_multivariate_normal

ch.manual_seed(0)

# Ground truth: a correlated 2-D Gaussian.
loc = ch.tensor([0.0, 0.0])
covariance_matrix = ch.tensor([[1.0, 0.5], [0.5, 1.0]])
population = torch.distributions.MultivariateNormal(loc, covariance_matrix).sample(
    [100000]
)


# The truncation set: only points with x0 + x1 > 1 are ever observed.
def phi(x):
    return x.sum(dim=-1) > 1.0


S = population[phi(population)][:10000]
alpha = phi(population).float().mean().item()

# Fit on standardized data, moving phi through the same transform.
mean, std = S.mean(0), S.std(0)
# The default hyperparameters: 2500 steps, lr 1e-2, the Fisher schedule.
model = truncated_multivariate_normal.TruncatedMultivariateNormal(
    phi=lambda z: phi(z * std + mean), alpha=alpha
)
model.fit((S - mean) / std)

# Undo the transform on the way out.
recovered_loc = model.avg_loc_ * std + mean
recovered_cov = ch.diag(std) @ model.avg_covariance_matrix_ @ ch.diag(std)
```

| | mean | covariance |
|---|---|---|
| truth | (0, 0) | [[1, 0.5], [0.5, 1]] |
| sample mean and covariance | (1.042, 1.041) | [[0.447, −0.053], [−0.053, 0.436]] |
| recovered | (0.015, 0.047) | [[1.016, 0.491], [0.491, 0.963]] |

28% of the population survives. The sample's own statistics are off in every
entry, and even get the sign of the correlation wrong.

### Usage notes

**The truncation set is a plain callable.** `phi` maps a batch of shape
`(n, dims)` to a mask over it. Anything that answers "is this point observed?"
works; there is nothing to subclass.

**The dimension comes from the sample.** No model takes `dims`: `fit(S)`
reads it from `S.shape[1]`, so known parameters such as a covariance must
match the sample's width.

**`alpha` is optional.** It is the survival mass, the fraction of the
population inside the set, and it sizes the region the optimizer is kept in.
Omit it if you cannot measure it: the budget then starts at `min_radius` and
grows by a factor of `rate` per phase, while the projection still binds, up to
`max_radius`. `alpha=1` is rejected: with nothing truncated there is nothing
to correct, so fit the distribution directly.

**Hyperparameters are a keyword argument.** Every model runs on its config's
defaults; override any of them with `hyperparameters={"iterations": 5000}`.

**The Fisher schedule is the default.** It sets the step size from the
Hessian of the truncated likelihood, starting at `1 / L` and decaying as
`1 / (L + mu t)`, and re-measures both as the fit moves, so neither needs
tuning. Pass `hyperparameters={"optimizer": {"name": "sgd", "scheduler": None}}`
for a constant rate.

**Standardize multivariate normals first.** Fit on `(S - mean) / std` with
`phi` composed with the inverse transform, as above, and map the estimates
back: the raw data's scale slows the descent.

**Use the `avg_` estimates.** Every model exposes four: `avg_` (the mean of
the iterates after a burn-in, set by `avg_burn_in`), `ema_` (a bias-corrected
moving average), `final_` (the last iterate) and `best_` (the iterate with the
lowest validation loss). The averaged iterate is the one the convergence
guarantee is about; `best_` is the least reliable of the four in our tests.

**`model.summary()` reports how the fit went**: the data and survival mass,
the optimizer, scheduler, steps, stop reason and final losses, all four
estimates, how often the projection fired, the fitted model's own mass on the
truncation set (a mismatch with `alpha` means the fit has gone wrong) and the
curvature at the estimate. It has no standard errors or p-values: neither
analysis this follows gives an asymptotic distribution for the estimate.
Estimates are reported in the coordinates the model was fit in, so after
standardizing, map them back as in the Quickstart.

**Randomness comes from a `torch.Generator`.** Every model that draws, from
Monte Carlo losses to shuffles and validation splits, takes
`generator=torch.Generator().manual_seed(0)`; the same seed gives the same
estimates, and fitting leaves torch's global RNG as it was. Without one a
model draws from the global RNG, so a fit is reproducible only after
`torch.manual_seed`. A checkpoint saves the random states, so a resumed fit
[continues the same draws](#results-and-resume).

**Hyperparameters are a dict or a config instance.** A dict is validated
against the model's pydantic config, and keys the config does not declare
are ignored with a warning, so a misspelled key is audible rather than
silent. A config instance is copied, so the model never changes yours.

**Logging is off until you turn it on.** delphi logs through the standard
library under the `delphi` logger and installs no handler:

```python
import logging

logging.basicConfig(level=logging.INFO)
logging.getLogger("delphi.trainer").setLevel(logging.WARNING)  # per module
```

### Unknown truncation

When the set cannot be queried at all, a normal can still be recovered if the
set is not too complex, by the algorithm of Kontonis, Tzamos and Zampetakis
(2019), "Efficient Truncated Statistics with Unknown Truncation". It whitens
the sample, estimates the degree-`degree` Hermite expansion of a function that
mixes the set with the Gaussian, and minimizes a convex objective built from it
by projected L-BFGS over the whole sample (the paper uses SGD).
Leave out `phi`:

```python
import torch as ch
import torch.distributions

from delphi.distributions.truncated import truncated_multivariate_normal

ch.manual_seed(0)

# Observed only where x0 > -0.5 and x1 > -0.5; the fit is never told so.
population = torch.distributions.MultivariateNormal(ch.zeros(2), ch.eye(2)).sample(
    [50000]
)
inside = (population[:, 0] > -0.5) & (population[:, 1] > -0.5)
S = population[inside][:20000]

# The default hyperparameters: here degree 132, sized from the sample.
model = truncated_multivariate_normal.TruncatedMultivariateNormal()
model.fit(S)

# The set the fit implies, as a membership oracle.
recovered = model.truncation_set()
```

| | mean | covariance |
|---|---|---|
| truth | (0, 0) | [[1, 0], [0, 1]] |
| sample mean and covariance | (0.506, 0.512) | [[0.490, 0.004], [0.004, 0.477]] |
| recovered | (−0.010, 0.069) | [[1.024, 0.036], [0.036, 0.928]] |

**The degree sets the accuracy, and the sample sets the degree.** The
expansion of a set's indicator converges slowly, and at a fixed degree the
estimate keeps a bias that more samples do not remove; the paper's bound
shrinks as `degree ** (-1 / 4)`. Each of the basis's `C(k + d, d)`
coefficients is a sample mean, though, so past about one coefficient per
sample their noise outweighs the bias the degree removes. By default the
degree is the largest whose basis has no more terms than there are samples
estimating the coefficients (half the training sample), capped at 1200. With
20000 samples that is 1200 in one dimension, 132 in two, 35 in three, 19 in
four and 6 in ten, so more data buys more degree. Any `degree` can be set
explicitly, with a warning when its basis outgrows the sample.

**Know the covariance if you can.** Passed as `covariance_matrix`, it
whitens the sample by the truth and only the mean is learned, which leaves less to estimate. Both
estimators degrade as the survival mass falls, which `alpha` does not change:
here it only sizes the region the descent is kept in.

### Learning the truncation set

Every family above also accepts `phi=None`. It then learns the set first,
following Lee, Mehrotra and Zampetakis (2024), "Efficient Statistics With
Unknown Truncation, Beyond Gaussians": the sample, labeled 1, is mixed with draws from the family's
untruncated fit to it, labeled 0 at weight `truncation_set_rho`, and a
polynomial threshold of degree `truncation_set_degree` is fit to the labels
by L1 regression. The family then fits the samples inside the learned set by
the same procedure as with a known `phi`. Heavy-tailed families learn the set
in `log x`. The basis has `C(degree + d, d)` terms, so unless set the
degree is the largest up to 4 whose basis has at most 250 terms: 4 up to 6
dimensions, 3 up to 9, 2 up to 20, and 1 beyond. A family whose samples satisfy a polynomial identity,
such as the Dirichlet's coordinates summing to one or a Bernoulli's `x² = x`,
raises a `ValueError` naming the degree. For the normal,
`TruncatedMultivariateNormal(method="l1")` selects this route instead of
the Hermite expansion.

```python
import torch as ch
import torch.distributions

from delphi.distributions.truncated import truncated_exponential

ch.manual_seed(0)

# Observed only above 1; the fit is never told so.
population = torch.distributions.Exponential(ch.tensor([1.0])).sample([20000])
S = population[population[:, 0] > 1.0][:5000]

model = truncated_exponential.TruncatedExponential(None)
model.fit(S)

rate = model.avg_rate_
# The fitted torch distribution, at the averaged iterate.
fitted = model.avg_
fitted.rate, fitted.log_prob(S[:5])
# The learned set, as a membership oracle.
inside = model.truncation_set_(ch.tensor([[0.5], [2.0]]))
```

`truncation_set_learner="constrained"` learns the set instead with the
constrained regression of their 2026 paper (next section), against the same
untruncated fit; `truncation_set_tolerance` sets its `rho`. It needs that fit
only to be smooth with respect to the truth rather than close to it, but it
gains little when the fit puts almost no mass outside the set. The default
stays `"pu"`.

```python
model = truncated_exponential.TruncatedExponential(
    None, 1, hyperparameters={"truncation_set_learner": "constrained"}
)
model.fit(S)
```

### Learning from positive samples

`delphi.pu_learning.constrained_regression_set.ConstrainedRegressionSet`
learns a set from samples inside it and reference distributions that can only be
sampled, following Lee, Mehrotra and Zampetakis (2026), "Smoothed Analysis of
Learning from Positive Samples". The reference need only be smooth with respect
to the positives' distribution, and its support may be larger. Each fit solves
their constrained regression over polynomials of degree at most k,

```
min_p  mean_U |p(u)|   s.t.  mean_P min(p(x), 1) >= 1 - rho,
```

for positives P and reference draws U, and keeps `{p >= 1 - sqrt(rho)}`, which
holds at least `1 - sqrt(rho)` of the positives. The program's Lagrangian is a
weighted quantile regression, at level 1/2 on U and 1 on P, which the same
interior point solver as the L1 regression solves; a search on the multiplier
meets the constraint. That program is
`delphi.algorithms.constrained_regression.ConstrainedRegression`. The learner runs
this in rounds, each restricting the positives and the reference to the
intersection of the sets so far, and returns the intersection. Given several
references, at least one of them close to the positives' distribution, it learns
against each, keeps those whose set holds held-out positives, and intersects
them.
`learn_truncation_set(..., learner="constrained")` wraps it.

```python
import torch as ch
import torch.distributions

from delphi.pu_learning import constrained_regression_set
from delphi.torchnomials import hermite

ch.manual_seed(0)

truth = torch.distributions.MultivariateNormal(ch.zeros(2), ch.eye(2))
population = truth.sample([50000])
# Observed only inside a disc.
positive = population[(population - ch.tensor([0.5, 0.0])).norm(dim=1) <= 1.0]

# The reference: any distribution, here a Gaussian close to the truth.
reference = torch.distributions.MultivariateNormal(
    ch.full((2,), 0.2), 1.3 * ch.eye(2)
)
learner = constrained_regression_set.ConstrainedRegressionSet(
    hermite.Hermite(4, 2, prob=True, norm=True)
).fit(positive, [reference])

inside = learner(ch.tensor([[0.5, 0.0], [2.0, 2.0]]))
# The learned set's mass under the reference, from fresh draws.
mass = learner.reference_mass_
```

The same learner detects truncation (their Corollaries 5.2 and 5.3). A sample
comes either from a distribution Q or from Q truncated to a set of mass at
most `1 - beta`. `delphi.detection.truncation.TruncationDetector` learns the
sample's support against Q, or a reference close to it, and calls the sample
truncated unless the learned set holds more than `1 - beta / 2` of the
reference.

```python
from delphi.detection import truncation

detector = truncation.TruncationDetector(
    hermite.Hermite(4, 2, prob=True, norm=True), beta=0.2
).fit(positive, truth)
detector.truncated_, detector.reference_mass_
```

## Truncated Regression

A linear model `y = w^T x + b + e`, `e ~ N(0, sigma^2)`, observed only where
`phi(y)` admits the response. Least squares on such a sample is biased
toward the set. All models live in `delphi.stats`.

| Model | Module | Example |
|---|---|---|
| `TruncatedLinearRegression`, `noise_var` given | [`truncated_linear_regression`](delphi/stats/truncated/truncated_linear_regression.py) | [Truncated Regression](#truncated-regression) |
| `TruncatedLinearRegression`, `noise_var=None` | [`truncated_linear_regression`](delphi/stats/truncated/truncated_linear_regression.py) | |
| `TruncatedLassoRegression` | [`truncated_lasso_regression`](delphi/stats/truncated/truncated_lasso_regression.py) | [Sparse regression](#sparse-regression) |
| `TruncatedProbitRegression` | [`truncated_probit_regression`](delphi/stats/truncated/truncated_probit_regression.py) | [Classification](#classification) |
| `TruncatedLogisticRegression` | [`truncated_logistic_regression`](delphi/stats/truncated/truncated_logistic_regression.py) | |
| `TruncatedMultinomialLogisticRegression` | [`truncated_multinomial_logistic_regression`](delphi/stats/truncated/truncated_multinomial_logistic_regression.py) | [Classification](#classification) |

```python
import torch as ch

from delphi.stats.truncated import truncated_linear_regression

X = ch.randn(20000, 10)
y = X @ ch.ones(10, 1) + 0.5 + ch.randn(20000, 1)


def phi(z):
    return z > 4.0


kept = phi(y).flatten()
model = truncated_linear_regression.TruncatedLinearRegression(
    phi, kept.float().mean().item(), noise_var=1.0
)
model.fit(X[kept], y[kept])
model.coef_, model.intercept_
intervals = model.confidence_intervals(level=0.95)
intervals.coef.lower, intervals.coef.upper
print(model.summary())
```

- **`phi` sees the response**, shaped `(n, m, 1)`, and returns a mask or a
  survival probability.
- **`alpha`** sets the projection radius `r* = 4 log(2 / alpha) + 7`, unless
  the `radius` hyperparameter is given. Pass `None` when it is unknown: the
  radius then grows by `rate` each phase until the projection stops binding.
- **`noise_var=None`** learns the noise variance with the weight; read it
  from `variance_` (and `avg_`, `ema_`, `final_`, `best_variance_`). There
  `alpha` sets the projection set's `1 / alpha` instead, 1 when it is `None`.
- **`model.confidence_intervals(level=0.95)`** returns Wald intervals as a
  `ConfidenceIntervals`, whose `coef`, `intercept` (None without one) and
  `variance` (None when `noise_var` is given) each hold `lower` and `upper`
  bounds shaped as `coef_`, `intercept_` and `variance_`, on the scale of
  the data passed to `fit`. `estimate` picks the iterate, a
  `constants.Estimator` (`"avg"` by default). `model.covariance()` is their
  asymptotic covariance, the inverse Fisher information of the sample at
  the estimate: the truncated NLL's Hessian in the weight for a known
  variance, and in the natural parameters `(w / sigma^2, 1 / sigma^2)`,
  carried to `(w, sigma^2)` by the delta method, for a learned one.
  `summary()` lists the 95% intervals. Dependent data has none.
- **`sampler`** estimates `P(z in S)` and the conditional moments for the
  loss; rejection sampling by default.
- **`dependent=True`** learns a linear dynamical system
  `x_{t+1} = A x_t + b + w_t` from one trajectory observed only where `phi`
  admits the state. Pass the pairs `(x_t, x_{t+1})` with both states
  observed, in temporal order, as the rows of `X` and `y`; the noise
  covariance as `noise_var`; and as `alpha` a lower bound on the chance
  that an observed state's successor is observed. `fit_intercept=False`
  fits a system without the drift b. The leading `warm_start_fraction` of the
  pairs, a quarter by default, warms up the fit, and the descent takes the
  rest once, in order. `coef_` estimates A and `intercept_` b.

### Sparse regression

`TruncatedLassoRegression` fits a k-sparse `w` from fewer samples than
dimensions, Daskalakis, Rohatgi and Zampetakis (2020): it minimizes the
truncated NLL plus `l1 ||w||_1` by projected SGD, one sample per step, kept
in `E_r = {w : ||X w + b - y||_2 <= r sqrt(n)}`, from the smallest-L1 point
of `E_r`, averaging the iterates. The noise variance must be known.

```python
import torch as ch

from delphi.stats.truncated import truncated_lasso_regression

w = ch.zeros(1000, 1)
w[:5] = 1.0
X = ch.randn(2000, 1000)
y = X @ w + ch.randn(2000, 1)


def phi(z):
    return z.abs() < 4.0


kept = phi(y).flatten()
model = truncated_lasso_regression.TruncatedLassoRegression(
    phi, kept.float().mean().item(), noise_var=1.0, fit_intercept=False
)
model.fit(X[kept][:400], y[kept][:400])
model.coef_.abs().topk(5).indices
```

- **`l1`** penalizes the coefficients of `y / sqrt(noise_var)`;
  `sqrt(log(d) / n)` by default.
- **`alpha`** sets the radius `r = 1 + 2 / sqrt(alpha)` of `E_r`, unless the
  `radius` hyperparameter is given; `None` grows it by `rate` each phase
  until the projection stops binding.
- **The step** is `3 / (mean_i ||x_i||^2 sqrt(N / p))` for `N` `iterations`
  over `p` columns, unless the optimizer section sets `lr`.
- **`delphi.stats.linear.lasso.Lasso`** is the untruncated lasso the start
  comes from, and `fit_constrained` its constrained form.

### Classification

The classifiers label a sample `y = 1{w^T x + b + e >= 0}`, with
`e ~ N(0, 1)` for probit and `e ~ Logistic(0, 1)` for logistic regression,
and keep it only where `phi` admits the latent `w^T x + b + e`.

```python
import torch as ch

from delphi.stats.truncated import truncated_probit_regression

X = ch.randn(20000, 10)
z = X @ ch.ones(10, 1) / 3.0 + 0.5 + ch.randn(20000, 1)


def phi(z):
    return z > -1.0


kept = phi(z).flatten()
y = (z >= 0).float()
model = truncated_probit_regression.TruncatedProbitRegression(phi)
model.fit(X[kept], y[kept])
model.coef_, model.intercept_
model.predict_proba(X[:5])
```

- **`phi` sees the latent**, shaped `(n, m, 1)`, and returns a mask or a
  survival probability. It must leave both labels some mass.
- **`alpha`** bounds every sample's mass on each label, at most 1/2. It
  sets the projection set, the weights whose latent means keep mass
  `alpha^2` on each label, unless the `radius` hyperparameter gives
  `log(1 / alpha')`. Pass `None` when it is unknown.
- **`sampler`** estimates each label's mass and noise score for the loss;
  stratified inverse-CDF sampling by default.

Multinomial logistic regression labels a sample with the largest of K
latents `z_k = w_k^T x + b_k + g_k`, `g_k ~ Gumbel(0, 1)`, and keeps it only
where `phi` admits the latent vector. Class 0 is the reference: its weights
are zero, so `coef_` holds classes 1 to K - 1.

```python
import torch as ch
import torch.nn.functional

from delphi.stats.truncated import truncated_multinomial_logistic_regression

X = ch.randn(20000, 10)
coef = ch.randn(2, 10) / 3.0
logits = torch.nn.functional.pad(X @ coef.T + 0.5, (1, 0))
z = logits + ch.distributions.Gumbel(0.0, 1.0).sample(logits.shape)


def phi(z):
    """Keep the hard samples: those whose top two latents are close."""
    top = z.topk(2, dim=-1).values
    return top[..., 0] - top[..., 1] < 0.8


kept = phi(z)
y = z.argmax(1, keepdim=True)
model = truncated_multinomial_logistic_regression.TruncatedMultinomialLogisticRegression(phi)
model.fit(X[kept], y[kept])
model.coef_, model.intercept_
model.predict_proba(X[:5])
```

- **`phi` sees the latent vector**, shaped `(n, m, K)`, and returns a mask
  or a survival probability shaped `(n, m)`.
- **`alpha`** bounds every sample's mass on each label, at most 1/K. It
  sets no projection set: the descent is unconstrained, since no analysis
  yet shows that the multinomial needs one.
- **`sampler`** draws each label's latents given that label wins.
- **`batch_size`** is 100 by default. The first step's gradient noise grows
  with the (K - 1)(d + 1) parameters, so raise it with them: 1000 for 202.

What truncation costs a classifier fit as if the data were untruncated
depends on the set. A set that keeps the hard samples, those near the
decision boundary, shrinks every class's weights; one that keeps the easy
samples inflates them. Either leaves the most likely label nearly where it
was but skews the probabilities: the naive fit is under-confident after the
first and over-confident after the second. A set that shifts the label mix
or biases one class against the rest, such as undersampling it, keeping it
only when clear-cut, or rarely seeing its strong cases, moves the
predictions themselves: the naive fit misses that class. Recalibrating on
held-out data cannot undo this, since that data is truncated too. The
truncated fit recovers the untruncated `predict_proba` from the truncated
sample alone, which is what thresholds, abstention and expected-cost
decisions rely on.

## Architecture

[`docs/training_plan.md`](docs/training_plan.md) is the design rationale
behind what follows.

### Ownership

One configuration describes a **fit**. Each component below owns one
decision, and no other component repeats it.

| Component | Owns | Module |
| --- | --- | --- |
| Model | The problem: parameters, objective, domain, optional curvature and measurements, and which estimate a fit reports (`adopt`) | `DelphiModel` in `delphi/delphi.py` |
| Algorithm | One run's update rule. `GradientDescent` takes a committed step per batch; the base `Algorithm` runs a model that owns its updates (`owns_updates=True`) | `delphi/algorithms/` |
| Projector | The feasible set: projects the parameters after each committed update and counts the movement | `delphi/algorithms/projector.py` |
| Phase policy | What happens between runs: whether another follows and how it changes the problem (`SinglePhase`, `WideningSublevel`, or a model's own) | `delphi/algorithms/phases.py` |
| Optimizer | The numerical step, selected by name in the config, and its measurements (gradient norm, Newton decrement) | `delphi/configs/optimizers.py`, `delphi/optim/` |
| Criterion | A stopping test over those measurements, which returns a `Convergence` | `delphi/algorithms/convergence.py` |
| Trainer | The loops over phases, epochs and batches, budgets, validation, checkpoints, events and the result | `delphi/trainer.py` |
| Callbacks | Observation only: progress bars, logging, recording | `delphi/callbacks.py` |

Only the trainer loops. It calls `algorithm.step(batch)` once per training
batch, or once per epoch with `None` for a self-contained solver. A
`StepResult` holds an optional detached scalar loss, losses by optimizer
role for a model with several objectives (summed into the loss when it is
omitted, and logged as `loss_<role>`), scalar metrics and the committed
updates by name. With `accumulate_grad_batches=2`, four batches
are four iterations and two updates; only a committed update advances a
schedule, the projection or parameter recording.

### The fit lifecycle

`estimator.fit(data)` builds the loaders and calls
`Trainer.fit(model, train_loader, val_loader)`, which resolves a plan from
the model's config, runs it and hands the result to `model.adopt`.

```text
on_fit_start
optional warm start, then main phases until the phase policy settles:
  on_phase_start                      (model.pre_phase_hook in a main phase)
  fresh Algorithm(stage, model), then each epoch:
    on_epoch_start
    each batch -> algorithm.step -> projection -> on_update per committed update
      every val_interval batches: on_validation_start, on_validation_end
    end-of-epoch validation, epoch-level criteria
    on_epoch_end
  on_phase_end(RunResult)
  policy.evaluate, then policy.settled; prepare_next if another phase follows
model.adopt(procedure)                (the parameters on_fit_end sees)
on_fit_end(ProcedureResult)
```

`on_exception` fires instead when anything raises, then the error
propagates. The warm start emits the phase events too; its stage has
`warm_start=True`. Callbacks only observe. Pass them to a fit as a mapping
from event name to functions, or as objects with some `on_*` methods; name
built-ins (`"progress"`, `{"name": "store", "path": "runs/a"}`) in the
config's `callbacks` list so the run's config records them. Each function
takes `(trainer, model, event)`.

### Stopping rules

A run ends on a **budget**, a **criterion**, or both on the same step. The
run records them separately, since a budget alone never certifies
convergence.

| Test | Set by | Checked | Certifies convergence |
| --- | --- | --- | --- |
| Budget | `iterations` or `epochs`, one of them | Each batch, each epoch | No: `run.limit` |
| `gradient_norm` | `stop`, or `early_stopping` with `grad_tol` and `grad_tol_window` | Each committed update | Yes |
| `decrement` | `stop`, or always under Newton | Each committed update | Yes |
| `loss_change` | `stop`, or `early_stopping` under LBFGS | Each committed update | Yes |
| `loss_tol` | `early_stopping` | Each epoch | Yes |
| `patience` | `early_stopping` | Each epoch | No: ends the run |
| Model | `should_stop` or a step's stop reason | Each update | Yes |
| Phases | `max_phases`; the phase policy's tolerances | Each phase | A tolerance, yes; the cap, no |

- **Defaults by optimizer.** SGD, Adam and AdamW default to `gradient_norm`,
  LBFGS to `loss_change`, Newton to `decrement`. Only Newton's runs without
  `early_stopping`. `grad_tol` defaults to 0, which leaves the default
  gradient test out. `early_stopping=True` warns when it enables no test:
  set `grad_tol`, `loss_tol`, `patience` or `stop`.
- **`stop` replaces the defaults.** A listed criterion always runs, whatever
  `early_stopping` says; the first met stops. Each is a section selected by
  `name`, or a bare name for its defaults:
  `"stop": [{"name": "gradient_norm", "tol": 1e-6}, "loss_change"]`.
- **Results.** `run.limit` is the budget reached (`Limit.ITERATIONS`,
  `EPOCHS` or `PHASES`) and `run.convergence` the criterion met, with its
  value, tolerance and step count; both are set when they coincide.
  `Convergence.converged` is False for a test that only ends the run, such
  as patience. `run.stop_reason` and `run.model_stop_reason` are deprecated
  views of these.
- **Phases.** `procedure.stop_reason` says why no further phase ran,
  `procedure.phase_convergence` is the criterion the last phase met, and
  `procedure.limit` is `Limit.PHASES` when `max_phases` ended the procedure.
  `procedure.converged` (also `model.converged_`) is the overall answer: two
  phases that each exhaust their budget do not converge unless the policy's
  tolerance on the change between their best validation losses is met.

### Configuration

Pass one dictionary or a typed config as `hyperparameters=` to the
estimator. Explicit settings take priority over the estimator's defaults.
Unknown keys produce a warning and are ignored. `model.hp` holds
the resolved config; the trainer never swaps it out.

```python
import torch as ch
import torch.distributions

from delphi.distributions.truncated import truncated_exponential

population = torch.distributions.Exponential(ch.tensor([1.0])).sample([20000])
S = population[population[:, 0] > 1.0][:3000]

hyperparameters = {
    "optimizer": {"name": "sgd", "lr": 0.01, "momentum": 0.9},
    "iterations": 200,
    "early_stopping": True,
    "stop": [{"name": "gradient_norm", "tol": 1e-3, "window": 10}],
    "phases": {
        "name": "widening_sublevel",
        "schedule": "geometric",
        "rate": 1.5,
        "max_radius": 8.0,
        "loss_tol": 1e-3,
    },
    "max_phases": 4,
    "record_times": True,
    "callbacks": ["progress"],
}
model = truncated_exponential.TruncatedExponential(
    None, hyperparameters=hyperparameters
)
model.fit(S)
```

- **Optimizers** are sections selected by `name` (`sgd`, `adam`, `adamw`,
  `lbfgs`, `newton`, or one registered with
  `DelphiModel.register_optimizer`). A section validates only its own
  method's options, so Adam's `betas` on SGD is an error. Its `scheduler`
  is a section too: `{"name": "step", "step_size": 10}` or just
  `"fisher"`. A single optimizer has the role `"main"`.
- **Roles.** A model with several optimizers names them,
  `"optimizers": {"generator": {"name": "adam", "lr": 2e-4}, "critic":
  {"name": "adam", "lr": 1e-4}}`, and says which parameters each updates
  with `parameter_groups_for(role)` or `configure_optimizers`. Each role
  has its own scheduler and update count, and `on_update` reports the role.
  `optimizer` and `optimizers` are exclusive.
- **Phases.** `{"name": "single"}` trains once. `{"name":
  "widening_sublevel"}` retrains on a wider sublevel set until the best
  validation loss settles: `schedule` is `auto` (a known radius stays
  fixed, an unknown one grows geometrically), `additive` (+1) or
  `geometric` (times `rate`), up to `max_radius`; `loss_tol`,
  `relative_loss_tol` and `increase_tol` are thresholds on the change in
  the best loss between phases. Fields left out read the config's `rate`,
  `max_radius` and `phase_*` fields. A model chooses its own default.
- **Projection.** `project=False` disables the optional projection; the
  model still enforces its mathematical domain. `projection_set="default"`
  is the model's set (for the exponential families, the NLL sublevel set,
  also spelled `"sublevel"`). Supply a `ProjectionSet` instance or a function
  such as `lambda w: w.clamp(-5, 5)` for a fixed alternative; it receives the
  joint natural parameters of a distribution or the weight matrix of a
  regression and returns a finite tensor of the same shape, dtype and device.
- **Budgets and recording.** Set one of `epochs` and `iterations`; naming
  one replaces the other's default and naming both is an error.
  `record_params_every` keeps iterates for the `avg_`, `ema_` and `best_`
  estimates, `record_times` the wall time of each committed update, and
  `val_interval` adds mid-epoch validation. `validation_pass` says which
  passes advance patience and a plateau scheduler: `"epoch"` or `"interval"`.
- **Composed configs.** A model that runs another fit holds its config as a
  field: constrained regression's `l1` section configures each inner L1
  solve, apart from its own `max_solves` and `multiplier_tolerance`.
- **Older spellings.** Flat optimizer fields (`lr`, `sgd_momentum`,
  `newton_ridge`, `scheduler`), `algorithm`, `projection_schedule`,
  `Trainer.train_model` and `run.stop_reason` still work and warn; they
  translate to the forms above.

### Results and resume

`model.procedure` holds the record of the last fit.

```python
procedure = model.procedure
run = procedure.final
print(run.algorithm, run.iterations, run.updates)
print(run.limit, run.convergence)
print(procedure.converged, procedure.stop_reason, procedure.phase_convergence)
print(run.config.model_dump())
```

`procedure.warm_start` is separate from `procedure.phases`. Each `RunResult`
holds the algorithm's description, its config, the histories, the update
counts by name, `update_times` and the model's own `metrics`. The estimates
derive from the recorded iterates: `avg_params`, `ema_params`,
`best_params` and `final_params`. A `store` callback logs the config and each
epoch's losses and metrics to a cox store.

A checkpoint carries what a resume needs: the weights, every optimizer and
scheduler by role, the algorithm's and the model's state, the histories, the
phase, the position in the epoch and the random state. `checkpoint_every=n`
saves one to `checkpoint_dir` every `n` epochs, and `trainer.checkpoint_state()`
returns one from a callback at an epoch end or an interval validation. Pass it
to `Trainer.fit` with loaders that replay the same epoch order:

```python
path = f"{directory}/{constants.CKPT_NAME_LATEST}"
checkpoint = ch.load(path, weights_only=False)
trainer.Trainer.fit(
    model, train_loader, val_loader, checkpoint=checkpoint
)
```

The procedure continues in the stage the checkpoint was saved in, the warm
start or any phase, with the finished stages' records and the phase policy
restored. The random states of the CPU, the model's generator and, on a
machine with as many GPUs, CUDA are restored too, so on the CPU the resumed
fit gives the same iterates as an uninterrupted one. Resume through
`Trainer.fit`: an estimator's own `fit` takes no checkpoint.

### Custom models

A model subclasses `DelphiModel[Config]` and sets `defaults`. It supplies a
scalar `compute_loss` (or a `criterion`), and optionally `regularize`,
`hessian` for Newton, `prepare_batch` for work done once per batch, and
`batch_metrics`. `Trainer.fit(model, train_loader, val_loader)` trains it with
no plan or algorithm to write. To build optimizers yourself, override
`configure_optimizers` to return one optimizer, a mapping from role to
optimizer, or `None`; read the config's section with `optimizer_options(role)`.

```python
import torch as ch
import torch.utils.data

from delphi import delphi, trainer
from delphi.configs import base


class Regression(delphi.DelphiModel[base.DelphiConfig]):
    """Linear regression with a ridge penalty and a faster bias."""

    defaults = base.DelphiConfig

    def __init__(self, dims, **kwargs):
        super().__init__(**kwargs)
        self.weight = ch.nn.Parameter(ch.zeros(dims))
        self.bias = ch.nn.Parameter(ch.zeros(()))
        self.penalty = 1.0

    def compute_loss(self, batch, criterion=None):
        x, y = batch
        return (x @ self.weight + self.bias - y).square().mean()

    def regularize(self, batch):
        return self.penalty * self.weight.square().sum()

    def configure_optimizers(self):
        options = self.optimizer_options()
        return ch.optim.SGD(
            [
                {"params": [self.weight]},
                {"params": [self.bias], "lr": 10 * options.lr},
            ],
            lr=options.lr,
        )


x = ch.randn(256, 3)
y = x @ ch.tensor([1.0, -2.0, 0.5]) + 0.3
loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(x, y), batch_size=32
)
model = Regression(3, hyperparameters={"iterations": 100})
procedure = trainer.Trainer.fit(model, loader, loader)
```

A model that changes its problem between runs supplies a **phase policy** by
defining `make_phase_policy`, which returns a new policy for each fit. The
trainer calls `evaluate(run)` after each phase for the criterion it met, if
any; `settled(run)` for the reason no further phase can change the problem,
or `None`; and `prepare_next()` to change it when another phase follows.
`max_phases` still caps them. The next phase builds fresh optimizers and
state.

```python
class HalvePenalty:
    """Train three phases, halving the model's penalty before each."""

    name = "HalvePenalty"

    def __init__(self, model, phases=3):
        self._model = model
        self._left = phases - 1

    def evaluate(self, run):
        return None

    def settled(self, run):
        return "penalty schedule done" if self._left == 0 else None

    def prepare_next(self):
        self._left -= 1
        self._model.penalty /= 2


class Annealed(Regression):
    def make_phase_policy(self):
        return HalvePenalty(self)
```

A solver that makes every update itself sets `owns_updates = True` and
implements `train_batch` returning a `StepResult`; an `Algorithm` subclass
passed to `Trainer.fit(..., algorithm=MyAlgorithm)` replaces the update
rule. The model's `adopt(procedure)` takes the finished fit's result,
before `on_fit_end`: an estimator overrides it, calling `super().adopt`
first, to pick the reported estimate. `post_warm_start_hook` receives the
warm start's record and `post_phase_hook` can still end phases itself.

### Models

A projected model supplies `default_projection_set` and
`project_parameters`, which the projector calls. The solvers behind L1 and
constrained regression are algorithm modules of their own: `fista.py` (the
lasso), `interior_point.py` (quantile regression) and `multiplier_search.py`
(the phase policy of constrained regression), each usable without a model.

The truncated distributions add two layers on top of this:

- **`delphi/probability/exponential_family/<family>.py`** wraps the torch distribution in
  natural parameters: its sufficient statistic `T(x)`, `to_natural`,
  `to_canonical` and `log_prob`.
- **`delphi/distributions/truncated/truncated_<family>.py`** is the model. It
  subclasses `TruncatedExponentialFamilyDistribution`, which supplies the
  truncated NLL, its Hessian and the NLL's sublevel set (`SublevelSet`) as
  its projection set. The family adds its starting point
  (`_calc_emp_model`), the domain of its parameters (`_constraints`) and the
  names of its estimates, which torch's names follow (`avg_rate_`,
  `avg_loc_`, ...). `avg_`, `ema_`, `final_` and `best_` return the fitted
  torch distribution itself.

The truncated linear models also supply a `default_projection_set()` and
a `project_parameters()` method. The projector handles when to project and
the phase policy how to adjust the radius. `StatisticalModel.refine()` can take optional
Newton steps after fitting a model that supplies its Hessian.
`delphi/stats/linear_model.py`'s `LinearModel` owns the prediction
`h_W(x) = x W`, the design matrix and the `avg_`, `ema_`, `final_` and
`best_` estimates of `coef_` and `intercept_`.
`delphi/stats/truncated/truncated_linear_model.py`'s `TruncatedLinearModel`
adds the oracle, the start inside the projection set and `summary()`. A
model supplies its criterion from `delphi/stats/truncated/losses.py`
(`TruncatedGaussianNLL` for known-variance regression), its Hessian as
`_hessian` and its constrained projection set as
`_constrained_projection_set`. The sets live in `delphi/projection_sets/`:
the `ProjectionSet` base, whose `project` bisects towards the set's anchor
for a set that defines only `contains`, and one module per set.

Truncation sets are plain callables. `delphi/oracle.py` holds the stateful
ones: `Identity`, which admits every sample, and `RecoveredSet`, the set an
unknown-truncation fit implies. The Hermite polynomials that fit uses live
in `delphi/torchnomials/`.

### Polynomials

`delphi/torchnomials/` holds polynomial families in torch, built on an
abstract `Polynomial` over total-degree multi-indices, and `ProductPolynomial`
for families built from univariate polynomials. Each family is orthogonal
under a weight measure, and `norm=True` makes it orthonormal there.

| Class | Module | Orthogonal under, or what it does | Example |
|---|---|---|---|
| `Polynomial` | [`polynomial`](delphi/torchnomials/polynomial.py) | Abstract: a basis of total degree at most `degree` in `dims` variables, its squared norms and weight, `fit` and evaluation | |
| `ProductPolynomial` | [`polynomial`](delphi/torchnomials/polynomial.py) | Abstract: a basis of products `P_V(x) = prod_i P_{V_i}(x_i)` of univariate polynomials | |
| `Hermite` | [`hermite`](delphi/torchnomials/hermite.py) | Physicist `H_n`, the default: `N(0, 1/2)` in each coordinate | [Hermite expansion](#hermite-expansion) |
| `Hermite(prob=True)` | [`hermite`](delphi/torchnomials/hermite.py) | Probabilist `He_n`: `N(0, 1)` in each coordinate | [Hermite expansion](#hermite-expansion) |
| `Laguerre` | [`laguerre`](delphi/torchnomials/laguerre.py) | Generalized `L_n^(a)`: `Gamma(alpha + 1, 1)` in each coordinate, `Exp(1)` at the default `alpha=0` | [Orthonormal under any distribution](#orthonormal-under-any-distribution) |
| `EmpiricalOrthonormal` | [`empirical`](delphi/torchnomials/empirical.py) | A base family's span, orthonormalized under draws from any `reference` distribution | [Orthonormal under any distribution](#orthonormal-under-any-distribution) |
| `Transformed` | [`transformed`](delphi/torchnomials/transformed.py) | A base family evaluated in coordinates `t(x)`: orthogonal under the base's weight pulled back through `t` | [Polynomials in new coordinates](#polynomials-in-new-coordinates) |

#### Hermite expansion

`Hermite` gives the physicist (default) or probabilist (`prob=True`) Hermite
polynomials. Fitting to samples expands their density ratio to the weight:

```python
from delphi.torchnomials import hermite

poly = hermite.Hermite(degree=10, dims=2, prob=True, norm=True)
poly.fit(samples)       # c_V = mean(P_V) / ||P_V||^2
values = poly(points)   # sum_V c_V P_V(points)
```

#### Orthonormal under any distribution

`Laguerre` gives the generalized Laguerre polynomials `L_n^(a)`, orthogonal
under `Gamma(alpha + 1, 1)`: `alpha=0` (the default) is `Exp(1)`. For any
other distribution that can be sampled, `EmpiricalOrthonormal` makes a family
orthonormal under draws from it, with the same `fit` and evaluation:

```python
import torch.distributions

from delphi.torchnomials import empirical, laguerre

reference = torch.distributions.Independent(torch.distributions.Gamma(conc, rate), 1)
poly = empirical.EmpiricalOrthonormal(laguerre.Laguerre(degree=6, dims=2), reference)
```

#### Polynomials in new coordinates

`Transformed` evaluates a family in new coordinates, such as polynomials in
`log x` for a heavy-tailed sample:

```python
import torch.distributions.transforms

from delphi.torchnomials import hermite, transformed

log = torch.distributions.transforms.ExpTransform().inv
poly = transformed.Transformed(hermite.Hermite(4, prob=True, norm=True), log)
```

### Adding a distribution

1. Write the family class in `delphi/probability/exponential_family/`, and check
   `<T(x), theta> + log h(x) - log_prob(x)` is constant across samples.
2. Write the truncated model. If the untruncated MLE has a closed form,
   `_calc_emp_model` returns it. If not, it returns a rough start and the
   family's config enables the warm start
   (`WarmStartedExponentialFamilyDistributionConfig`), which refines that
   start to the untruncated MLE.
3. Test it with `helpers.assert_family_recovers` and
   `helpers.assert_family_distinguishes`, as the existing
   `truncated_*_test.py` modules do.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the pull request flow and
releases, and [AGENTS.md](AGENTS.md) for the coding conventions.

```bash
just check                 # ruff format, ruff check, pylint --errors-only, mypy
just test                  # tests affected by your changes
just test --testmon-noselect   # the full suite
just test -m "not slow"    # skip fits over a minute, as the merge queue does
just test -m "not slow and not long"   # skip fits over ten seconds, as a PR does
just test <path> -n 0 --log-cli-level=INFO   # show training logs, serially
just cov                   # branch coverage of delphi/
```

## Citing

If you use delphi in your work, please cite it:

```bibtex
@software{stefanou_delphi,
  author  = {Stefanou, Patroklos},
  title   = {delphi: statistics and machine learning in PyTorch},
  url     = {https://github.com/ocular-ai/delphi.ai},
  version = {0.3.0},
  year    = {2026},
}
```

Please also cite the papers whose algorithms the models you use implement.
Each model lists them in its `references`, and `papers.cited_by` adds its
bases' papers:

```python
from delphi.base import papers
from delphi.stats.truncated import truncated_linear_regression

model = truncated_linear_regression.TruncatedLinearRegression
for paper in papers.cited_by(model):
    print(paper.bibtex)
```

[CITATION.cff](CITATION.cff) lists every paper delphi cites; `just citation`
rewrites its references from `delphi/base/papers.py`.

## License

MIT.

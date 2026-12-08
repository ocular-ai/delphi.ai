# Performance

Where each estimator's fit spends its time, read from py-spy profiles of
`just benchmark`. It sets the work of the faster-fits PR; rerun the
benchmark after a change and update the rows it moves.

Measured on an Intel i7-1250U, Python 3.14, torch 2.10, one torch thread,
seed 0. Seconds and steps are from `just benchmark` without the profiler;
the 46 fits took 315 s together. Frames come from
`just benchmark --profile --profile-format speedscope` and count only the
timed fit, not data generation. A *self* frame is the innermost Python
frame of a sample, native calls it makes included; a *cumulative* frame is
any delphi frame on the stack, less the trainer's loop. Shares are of the
fit's samples.

## Shared bottlenecks

Four costs account for most of the time, and each fix lands in one place.

1. **Rejection sampling in the exponential-family NLL.** Every step of the
   33 known-truncation family fits draws a fresh sample from the current
   parameters and keeps what lands in the set (`rejection_sample` under
   `TruncatedExponentialFamilyDistributionNLL.forward`): 14% to 58% of the
   fit, worst for von Mises (58%, whose torch sampler is itself a rejection
   loop), inverse Wishart (47%), Wishart and multinomial (42%). Fix: draw
   one pool per phase and reweight it by importance to the current
   parameters, or draw by inverse CDF where the set is an interval.
2. **The projection hook's full-sample NLL.** `step_post_hook` projects
   onto the NLL sublevel set after every step, and the bisection in
   `ProjectionSet.project` evaluates `_compute_nll` over the whole sample up
   to 50 times: 14% to 33% of those same fits (multivariate normal 33%,
   normal 31%), and 88% of the slowest test. For an exponential family the
   NLL is `A(theta) - theta . mean T(S)`, so precomputing the mean
   sufficient statistic makes each evaluation independent of the sample
   size.
3. **Monte Carlo latent moments in the regressions and classifiers.**
   `GaussianRejectionSampler.moments` (linear 64%, lasso 28%),
   `StratifiedLatentSampler` (logistic 74%, probit 68%) and
   `StratifiedGumbelSampler` (multinomial logistic 96%, 100 ms a step)
   redraw per-row latents at every step. For an interval phi the Gaussian
   moments and label masses have closed forms through the normal CDF;
   otherwise one draw per fit, reweighted, would serve every step.
4. **Distribution validation and per-row indexing.** torch's argument
   checks (`_Symmetric.check`, `_IntegerGreaterThan.check`, `_Simplex.check`,
   `MultivariateNormal.__init__`) take 5% to 18% of the family fits, since
   each step builds new distributions; `validate_args=False` in the hot
   loop removes them. `Dataset.__getitem__` row by row takes 19% to 26% of
   the unknown-concentration families and up to 26% of the unknown
   truncation fits; index the tensors a batch at a time.

The unknown-truncation normals are the exception: 42% to 75% of their fit
is `ProductPolynomial.basis`, the Hermite basis evaluated again on a sample
it has already seen (`_make_dataset`, then `RecoveredSet`). Computing it
once per fit and reusing it removes most of that. L1, constrained and plain
lasso regression finish in under a second.

## Per estimator

Slowest first.

| Estimator | Seconds | Steps | ms/step | Top self frames | Top cumulative frames | Suggested fix |
|---|---:|---:|---:|---|---|---|
| TruncatedMultinomialLogisticRegression | 31.2 | 303 | 103.0 | 85% `StratifiedGumbelSampler._chunk_moments`<br>9% `_wide_margin`<br>2% `Tensor.__rsub__` | 68% `TruncatedClassification.compute_loss`<br>68% `DelphiModel.compute_loss`<br>68% `TruncatedCE.forward` | Gumbel latent moments by stratified draws, 100 ms a step: draw once per fit and reweight, or fewer strata per row. |
| TruncatedLinearRegression | 22.6 | 5000 | 4.5 | 55% `GaussianRejectionSampler.moments`<br>5% `_engine_run_backward`<br>5% `TruncatedLinearRegression.latent_phi` | 70% `TruncatedLinearRegression.compute_loss`<br>66% `TruncatedGaussianNLL.forward`<br>64% `GaussianRejectionSampler.moments` | Interval phi: exact truncated-normal moments by CDF instead of 1000 rejection draws per row per step. |
| TruncatedLassoRegression | 18.5 | 20000 | 0.9 | 24% `GaussianRejectionSampler.moments`<br>12% `_engine_run_backward`<br>7% `TruncatedGaussianNLL.forward` | 45% `TruncatedLassoRegression.compute_loss`<br>39% `DelphiModel.compute_loss`<br>35% `TruncatedGaussianNLL.forward` | As linear regression: exact interval moments; 20k steps also want a stopping rule. |
| TruncatedInverseWishart | 13.5 | 1000 | 13.5 | 10% `_Symmetric.check`<br>8% `Wishart.calc_suff_stat`<br>8% `unvech` | 55% `DelphiModel.compute_loss`<br>54% `TruncatedExponentialFamilyDistributionNLL.forward`<br>47% `rejection_sample` | Validation in the loop (`_Symmetric.check`): build distributions with validate_args=False; batch the dataset. |
| TruncatedProbitRegression | 12.7 | 3010 | 4.2 | 62% `StratifiedLatentSampler._chunk_moments`<br>3% `_label_nll`<br>3% `StratifiedLatentSampler.label_moments` | 68% `StratifiedLatentSampler.label_moments`<br>64% `StratifiedLatentSampler._chunk_moments`<br>38% `TruncatedClassification.compute_loss` | Gaussian latent: label mass by the normal CDF instead of stratified draws. |
| TruncatedMultinomial | 12.2 | 2500 | 4.9 | 28% `Categorical.sample`<br>19% `Multinomial.log_prob`<br>9% `Multinomial.sample` | 56% `DelphiModel.compute_loss`<br>55% `TruncatedExponentialFamilyDistributionNLL.forward`<br>42% `rejection_sample` | Draw the rejection pool once per phase and reweight; torch's Multinomial sample and log_prob are slow. |
| TruncatedVonMises | 11.7 | 2500 | 4.7 | 47% `_rejection_sample`<br>5% `_eval_poly`<br>5% `_engine_run_backward` | 68% `DelphiModel.compute_loss`<br>64% `TruncatedExponentialFamilyDistributionNLL.forward`<br>58% `rejection_sample` | torch's VonMises sampler is itself a rejection loop: reuse a draw pool per phase. |
| KnownTruncationMultivariateNormal | 11.1 | 2500 | 4.4 | 10% `_batch_mahalanobis`<br>8% `MultivariateNormal.__init__`<br>5% `_Symmetric.check` | 36% `DelphiModel.compute_loss`<br>35% `TruncatedExponentialFamilyDistributionNLL.forward`<br>34% `KnownTruncationMultivariateNormal.step_post_hook` | Projection hook evaluates the full-sample NLL per bisection step: use sufficient statistics. |
| TruncatedWishart | 11.0 | 1000 | 11.0 | 11% `_Symmetric.check`<br>9% `Wishart.calc_suff_stat`<br>8% `TruncatedExponentialDistributionDataset.__getitem__` | 55% `DelphiModel.compute_loss`<br>50% `TruncatedExponentialFamilyDistributionNLL.forward`<br>42% `rejection_sample` | As TruncatedInverseWishart. |
| KnownTruncationMultivariateNormalKnownCovariance | 9.4 | 2500 | 3.8 | 13% `_batch_mahalanobis`<br>6% `MultivariateNormal.log_prob`<br>6% `rejection_sample` | 41% `DelphiModel.compute_loss`<br>40% `TruncatedExponentialFamilyDistributionNLL.forward`<br>28% `TruncatedExponentialFamilyDistribution.step_post_hook` | As KnownTruncationMultivariateNormal. |
| TruncatedContinuousBernoulli | 9.2 | 2500 | 3.7 | 14% `ContinuousBernoulli._cont_bern_log_norm`<br>9% `_engine_run_backward`<br>7% `ContinuousBernoulli.icdf` | 47% `DelphiModel.compute_loss`<br>35% `TruncatedExponentialFamilyDistributionNLL.forward`<br>35% `ContinuousBernoulli.log_prob` | Log-normalizer and icdf dominate: compute the normalizer once per step. |
| TruncatedRayleigh | 8.8 | 2500 | 3.5 | 10% `Exponential.rsample`<br>5% `rejection_sample`<br>4% `_GreaterThan.check` | 48% `DelphiModel.compute_loss`<br>45% `TruncatedExponentialFamilyDistributionNLL.forward`<br>24% `TruncatedExponentialFamilyDistribution.step_post_hook` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedDirichlet | 7.3 | 2500 | 2.9 | 24% `_Dirichlet.forward`<br>12% `Dirichlet.log_prob`<br>8% `_Simplex.check` | 49% `DelphiModel.compute_loss`<br>44% `TruncatedExponentialFamilyDistributionNLL.forward`<br>36% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedLogisticRegression | 7.2 | 2010 | 3.6 | 53% `StratifiedLatentSampler._chunk_moments`<br>15% `<lambda>`<br>3% `StratifiedLatentSampler.label_moments` | 74% `StratifiedLatentSampler.label_moments`<br>70% `StratifiedLatentSampler._chunk_moments`<br>43% `StatisticalModel.refine` | Label moments re-drawn every step and again in the Newton refinement: reuse one stratified draw per fit. |
| TruncatedGeometric | 7.2 | 2500 | 2.9 | 9% `Geometric.log_prob`<br>8% `rejection_sample`<br>8% `Geometric.sample` | 41% `DelphiModel.compute_loss`<br>38% `TruncatedExponentialFamilyDistributionNLL.forward`<br>21% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedPoisson | 7.2 | 2500 | 2.9 | 14% `Poisson.log_prob`<br>12% `Poisson.sample`<br>9% `_IntegerGreaterThan.check` | 42% `DelphiModel.compute_loss`<br>39% `TruncatedExponentialFamilyDistributionNLL.forward`<br>30% `Poisson.log_prob` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedNegativeBinomial | 7.1 | 2500 | 2.8 | 18% `NegativeBinomial.log_prob`<br>9% `_standard_gamma`<br>8% `NegativeBinomial.sample` | 44% `DelphiModel.compute_loss`<br>42% `TruncatedExponentialFamilyDistributionNLL.forward`<br>29% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedPareto | 6.5 | 2500 | 2.6 | 11% `Exponential.rsample`<br>6% `rejection_sample`<br>5% `TruncatedExponentialFamilyDistributionNLL.forward` | 47% `DelphiModel.compute_loss`<br>45% `TruncatedExponentialFamilyDistributionNLL.forward`<br>24% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedNormal | 6.4 | 2500 | 2.5 | 10% `MultivariateNormal.__init__`<br>7% `_batch_mahalanobis`<br>5% `_Symmetric.check` | 39% `DelphiModel.compute_loss`<br>38% `TruncatedExponentialFamilyDistributionNLL.forward`<br>31% `KnownTruncationMultivariateNormal.step_post_hook` | MultivariateNormal rebuilt and validated per step: validate_args=False; projection NLL by sufficient statistics. |
| TruncatedInverseGamma | 6.1 | 2500 | 2.4 | 11% `_standard_gamma`<br>8% `rejection_sample`<br>6% `Gamma.log_prob` | 50% `DelphiModel.compute_loss`<br>47% `TruncatedExponentialFamilyDistributionNLL.forward`<br>29% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedBeta | 6.0 | 2500 | 2.4 | 14% `_Dirichlet.forward`<br>8% `Dirichlet.log_prob`<br>8% `_Simplex.check` | 43% `DelphiModel.compute_loss`<br>42% `TruncatedExponentialFamilyDistributionNLL.forward`<br>27% `TruncatedExponentialFamilyDistribution.step_post_hook` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedNormalKnownVariance | 5.9 | 2500 | 2.4 | 8% `_batch_mahalanobis`<br>7% `_Symmetric.check`<br>6% `rejection_sample` | 43% `DelphiModel.compute_loss`<br>41% `TruncatedExponentialFamilyDistributionNLL.forward`<br>28% `MultivariateNormalKnownCovariance.__init__` | As TruncatedNormal. |
| TruncatedLogarithmic | 5.7 | 2500 | 2.3 | 23% `Logarithmic.sample`<br>6% `_IntegerGreaterThan.check`<br>6% `rejection_sample` | 53% `DelphiModel.compute_loss`<br>51% `TruncatedExponentialFamilyDistributionNLL.forward`<br>39% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedLevy | 5.4 | 2500 | 2.1 | 10% `Levy.log_prob`<br>8% `rejection_sample`<br>7% `Levy.sample` | 40% `DelphiModel.compute_loss`<br>36% `TruncatedExponentialFamilyDistributionNLL.forward`<br>21% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedWeibull | 5.2 | 2500 | 2.1 | 6% `PowerTransform._inverse`<br>5% `rejection_sample`<br>4% `Exponential.rsample` | 42% `DelphiModel.compute_loss`<br>39% `TruncatedExponentialFamilyDistributionNLL.forward`<br>28% `TruncatedExponentialFamilyDistribution.step_post_hook` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedBinomial | 4.8 | 2500 | 1.9 | 27% `Binomial.sample`<br>17% `Binomial.log_prob`<br>5% `rejection_sample` | 50% `DelphiModel.compute_loss`<br>48% `TruncatedExponentialFamilyDistributionNLL.forward`<br>36% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedExponential | 4.7 | 2500 | 1.9 | 12% `Exponential.rsample`<br>10% `rejection_sample`<br>5% `TruncatedExponentialFamilyDistributionNLL.forward` | 44% `DelphiModel.compute_loss`<br>41% `TruncatedExponentialFamilyDistributionNLL.forward`<br>28% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedBetaPrime | 4.7 | 1000 | 4.7 | 19% `TruncatedExponentialDistributionDataset.__getitem__`<br>16% `_standard_gamma`<br>5% `_GreaterThan.check` | 40% `DelphiModel.compute_loss`<br>38% `TruncatedExponentialFamilyDistributionNLL.forward`<br>32% `rejection_sample` | As TruncatedGammaUnknownConcentration. |
| TruncatedLogNormal | 4.5 | 2500 | 1.8 | 6% `Normal.sample`<br>6% `rejection_sample`<br>6% `Normal.log_prob` | 40% `DelphiModel.compute_loss`<br>37% `TruncatedExponentialFamilyDistributionNLL.forward`<br>25% `TruncatedExponentialFamilyDistribution.step_post_hook` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| UnknownTruncationMultivariateNormalKnownCovariance | 4.2 | 100 | 42.1 | 71% `ProductPolynomial.basis`<br>8% `UnknownTruncationMultivariateNormalDataset.__getitem__`<br>4% `Polynomial.fit` | 75% `ProductPolynomial.basis`<br>50% `RecoveredSet.weighted_indicator`<br>50% `Polynomial.__call__` | As UnknownTruncationMultivariateNormal. |
| TruncatedChi2 | 3.6 | 2500 | 1.4 | 10% `Gamma.log_prob`<br>8% `_standard_gamma`<br>6% `TruncatedExponentialDistributionDataset.__getitem__` | 42% `DelphiModel.compute_loss`<br>34% `TruncatedExponentialFamilyDistributionNLL.forward`<br>21% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedGumbel | 3.5 | 2500 | 1.4 | 6% `Distribution.__init__`<br>5% `rejection_sample`<br>5% `TruncatedExponentialFamilyDistributionNLL.forward` | 39% `DelphiModel.compute_loss`<br>37% `TruncatedExponentialFamilyDistributionNLL.forward`<br>27% `Gumbel.__init__` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedGammaUnknownConcentration | 3.5 | 1000 | 3.5 | 26% `TruncatedExponentialDistributionDataset.__getitem__`<br>8% `_standard_gamma`<br>6% `Gamma.log_prob` | 29% `DelphiModel.compute_loss`<br>26% `TruncatedExponentialDistributionDataset.__getitem__`<br>25% `TruncatedExponentialFamilyDistributionNLL.forward` | Per-row `Dataset.__getitem__`: index the tensors a batch at a time. |
| TruncatedInverseGaussian | 3.4 | 2500 | 1.4 | 18% `InverseGaussian.sample`<br>8% `InverseGaussian.log_prob`<br>7% `rejection_sample` | 47% `DelphiModel.compute_loss`<br>46% `TruncatedExponentialFamilyDistributionNLL.forward`<br>31% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| UnknownTruncationMultivariateNormal | 3.3 | 100 | 33.1 | 70% `ProductPolynomial.basis`<br>6% `UnknownTruncationMultivariateNormalDataset.__getitem__`<br>5% `Hermite.univariate` | 75% `ProductPolynomial.basis`<br>46% `UnknownTruncationMultivariateNormalBase._make_dataset`<br>45% `RecoveredSet.weighted_indicator` | Hermite product basis evaluated repeatedly on the same sample: compute it once per fit. |
| TruncatedGamma | 3.2 | 2500 | 1.3 | 10% `Gamma.log_prob`<br>8% `rejection_sample`<br>7% `_standard_gamma` | 40% `DelphiModel.compute_loss`<br>39% `TruncatedExponentialFamilyDistributionNLL.forward`<br>27% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedLaplace | 3.1 | 2500 | 1.2 | 11% `Laplace.rsample`<br>7% `Laplace.log_prob`<br>6% `TruncatedExponentialFamilyDistributionNLL.forward` | 42% `DelphiModel.compute_loss`<br>40% `TruncatedExponentialFamilyDistributionNLL.forward`<br>22% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedHalfNormal | 2.9 | 2500 | 1.2 | 9% `Normal.sample`<br>7% `rejection_sample`<br>6% `Normal.log_prob` | 42% `DelphiModel.compute_loss`<br>38% `TruncatedExponentialFamilyDistributionNLL.forward`<br>23% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedMaxwell | 2.9 | 2500 | 1.2 | 9% `rejection_sample`<br>7% `Maxwell.log_prob`<br>7% `Maxwell.sample` | 43% `DelphiModel.compute_loss`<br>40% `TruncatedExponentialFamilyDistributionNLL.forward`<br>25% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| TruncatedInverseGammaUnknownConcentration | 2.9 | 1000 | 2.9 | 20% `TruncatedExponentialDistributionDataset.__getitem__`<br>5% `_standard_gamma`<br>4% `_engine_run_backward` | 32% `DelphiModel.compute_loss`<br>28% `TruncatedExponentialFamilyDistributionNLL.forward`<br>20% `TruncatedExponentialFamilyDistribution.step_post_hook` | As TruncatedGammaUnknownConcentration. |
| TruncatedBooleanProduct | 2.3 | 2500 | 0.9 | 12% `rejection_sample`<br>9% `_not_both_set`<br>7% `Bernoulli.sample` | 56% `DelphiModel.compute_loss`<br>53% `TruncatedExponentialFamilyDistributionNLL.forward`<br>30% `rejection_sample` | Rejection draws in the NLL every step: reuse a pool per phase; validate_args=False. |
| UnknownTruncationNormalKnownVariance | 1.2 | 100 | 12.3 | 50% `Hermite.univariate`<br>16% `UnknownTruncationMultivariateNormalDataset.__getitem__`<br>10% `ProductPolynomial.basis` | 60% `ProductPolynomial.basis`<br>50% `Hermite.univariate`<br>37% `RecoveredSet.weighted_indicator` | As UnknownTruncationNormal. |
| UnknownTruncationNormal | 0.9 | 100 | 8.9 | 30% `Hermite.univariate`<br>26% `UnknownTruncationMultivariateNormalDataset.__getitem__`<br>12% `ProductPolynomial.basis` | 42% `ProductPolynomial.basis`<br>30% `Hermite.univariate`<br>27% `RecoveredSet.fit` | As UnknownTruncationMultivariateNormal, then per-row dataset indexing. |
| ConstrainedRegression | 0.6 | 7 | 82.0 | 35% `_step_length`<br>31% `L1Regression._newton`<br>6% `L1Regression.train_batch` | 82% `L1Regression.train_batch`<br>82% `ConstrainedRegression.train_batch`<br>35% `L1Regression._steps` | None needed. |
| L1Regression | 0.0 | 13 | 2.5 | 25% `L1Regression.pre_phase_hook`<br>25% `Module.__setattr__`<br>25% `L1Regression._residuals` | 75% `L1Regression.train_batch`<br>25% `L1Regression.pre_phase_hook`<br>25% `L1Regression._residuals` | None needed. |
| Lasso | 0.0 | 30 | 1.1 | 100% `Lasso._shrink` |  | None needed. |

## The slowest tests

The five slowest tests in `.test_durations`, profiled with
`just profile-speedscope <node>`. Shares are of the whole test.

| Test | Seconds | Where the time goes | Fix |
|---|---:|---|---|
| `truncated_poisson_test.py::test_phases_widen_a_budget_too_small_for_the_fit` | 73 | 88% in `step_post_hook`'s projection: `SublevelSet.contains` evaluates `_compute_nll`, whose `Poisson.log_prob` (42% self) and its `_IntegerGreaterThan.check` (17%) run on the whole sample per bisection step. | Bottleneck 2: NLL by sufficient statistics, no validation. |
| `truncated_beta_test.py::test_ten_dimensions_sum_threshold[known_truncation]` | 72 | 59% in `rejection_sample`; torch draws Beta through `_Dirichlet.forward` (52% self), and a sum threshold in ten dimensions keeps few draws. | Bottleneck 1: a reweighted pool per phase. |
| `truncated_linear_regression_test.py::test_10d_no_truncation[unknown_variance]` | 70 | 61% in `GaussianRejectionSampler.moments`, 35% under `evaluate`, which runs the same sampler on the validation set. With no truncation every draw is accepted, so the draws only estimate moments known in closed form. | Bottleneck 3: exact moments for an interval phi. |
| `unknown_truncated_multivariate_normal_known_covariance_test.py::test_ten_dimensional_ball` | 61 | 88% in `ProductPolynomial.basis` on ten-dimensional Hermite terms; the fit is 40%, and `RecoveredSet.__call__` in the test's own set-error check on 20000 draws most of the rest. | Cache the basis on the sample; score the set on fewer draws. |
| `truncated_weibull_test.py::test_twenty_dimensions_differing_shapes[known_truncation]` | 60 | 46% in `step_post_hook`'s projection, whose NLL runs `TransformedDistribution.log_prob` through `PowerTransform`; rejection draws (`Exponential.rsample`, 14% self) most of the rest. | Bottlenecks 2 and 1. |

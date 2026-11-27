# Joint multi-target regression: first full-size runs of the joint suites (2026-11-26)

Suites `joint_regression`, `marginal_ratio`, `density_parity` and `fm_multitarget`, one
seed (0), on CANFAR. Library `torchregress` at `40062c7`, harness at `0d03862`
(runs `release_20261126_1251` for the tabular group, `release_20261126_1252` for the
foundation-model group), with three exceptions: `joint_regression / mt_rf1` is from the
re-run on library `3c11d77` (run `release_20261126_1515`, after the fixes it prompted);
the six `density_parity` sets are from a re-run on library `8d64ef0` (run
`release_20261126_1910`, harness `5858b9f`); and the 1M-row `density_parity` job ran
earlier the same day on library `d917525` (run `release_20261126_1052`), before the
changes listed in section 2.

**Read this first.**

- One seed. Differences smaller than the standard errors quoted in the result files
  (`NLLGapSE`, about 0.02 to 0.04 nats on the 3- and 4-target synthetic designs) are not
  differences.
- `joint_regression` scores at most 1,000 test rows per job (`JOINT_MAX_TEST=1000`).
- `joint_regression / mt_scm20d` (16 targets) did not finish in these runs. It is in
  section 4.4, from a later run on library `a5c0d71`, together with the re-runs of the
  8- and 32-target jobs after the sampling changes; the tables of section 4 before 4.4
  do not include it.
- Two real sets have repeated target values (a price cap, rounding), on which a log score
  partly measures how sharply a model spikes; section 4.3 separates the two.
- Section 4.2 is a later run on library `8d64ef0`, the only one with three seeds.
- In the tables before section 4.4, `joint_nuisance_d32` ran without the three rows that
  sample only from a flow (`tr_JointRegressor_flow`, `ladder_FlowDependence`,
  `adapter_DensityEnsemble`), which did not finish then. Section 4.4 has every row, and
  they change the reading of 32 targets (finding 6).
- `tr_JointRegressor_*` rows are the estimator out of the box. It holds out 25% of the
  rows it is given (validation, recalibration, conformal calibration); the hand-written
  rows train on 85% and the suite gives them separate calibration rows.

## 1. Findings

1. **Where the default stands (`tr_JointRegressor_auto`: three copies of each network
   head, head types stacked).** On the nine finished `joint_regression` datasets it has
   the best log score on five (`joint_gauss_xcorr` 0.20 nats from the oracle,
   `joint_heavy_tail` 0.34, `joint_missing` 0.24, `joint_nuisance_d8` 0.66, `mt_rf1`),
   is second on three, each time behind the 3-flow `DensityEnsemble` row
   (`joint_nongauss` 0.30 against 0.27, about one standard error; `mt_enb` 2.22 against
   1.59; `mt_jura` 6.02 against 5.97), and seventh of 21 on `joint_nuisance_d32` (finding
   6). Its 90% conformal regions cover 0.88 to 0.93 except on `mt_jura` (0.81, finding 7).
   On `mt_scm20d` (16 targets, section 4.4) it is second of 25 rows with a density, again
   behind the 3-flow ensemble row (86.64 against 86.18), and its region covers 0.906.
2. **Nuisance parameters (`marginal_ratio`, 50,000 simulations, 2 parameters of
   interest).** With 2 to 254 nuisance parameters, and on the nonlinear design with 14,
   `MarginalRatioEstimator` and `JointRegressor` trained on the interest parameters are
   within 0.01 nats of the exact marginal posterior and within 0.005 of the Monte Carlo
   floor of the energy distance. A ratio over all parameters, marginalised afterwards,
   degrades as the number of nuisances grows (see the effective-sample-size table). sbi's
   NRE-C on the interest parameters is as accurate on the linear designs (0.002 to 0.015)
   and less so on the nonlinear one (0.023), and trains 5 to 12 times faster than
   `MarginalRatioEstimator`; sbi's NPE has gaps of 0.012 to 0.029.
3. **Nuisance targets (`joint_nuisance_d8`, `joint_nuisance_d32`: 2 targets of interest,
   6 and 30 nuisance targets).** A region calibrated for the interest pair covers 0.88 to
   0.93 for every method. Its median log volume is 0.48 (default, 8 targets) and 2.36
   (32 targets) against 0.05 and 2.07 for the oracle; the projection of a region
   calibrated for all targets covers 1.00 and has log volume 1.22 and 4.25, that is 2 and
   7 times larger.
4. **Against sbi and pzflow on real data (`density_parity`, six sets, library
   `8d64ef0`).** `JointRegressor()` has the best log score on five (`energy_efficiency`,
   `mt_enb`, `mt_jura`, `mt_rf1`, `mt_scm20d`) and is second on `california_housing`
   (0.135 against 0.122 for sbi's nflows NSF with the shared trainer). That gap comes
   from the 4.3% of test rows at the price cap, a repeated value: sbi's NSF scores -3.59
   nats there against -1.04, and is 0.10 nats behind on the other rows. With the targets
   jittered by 2% of a standard deviation `JointRegressor` leads on both sets with
   repeated values (0.196 against 0.267 on `california_housing`, -15.04 against -13.69
   on `mt_rf1`; section 4.3). On the energy score it is first on three sets, second on
   two (`mt_enb` behind torchregress BPF; `mt_jura` behind pzflow, 0.537 against 0.516
   on 72 test rows) and third on `mt_scm20d`, where pzflow has the best energy and
   variogram scores (0.80 against 0.91) with a log score of -0.46 against -3.34 and a
   90% highest-density region that contains 33% of the test rows.
5. **One million rows, 6 targets (library `d917525`).** `JointRegressor()` has the best
   log score (0.418; sbi NSF 0.566, torchregress NSF 0.606) and ties on energy and
   variogram scores, but takes 5,717 s to fit against 370 to 500 s for a single flow.
   pzflow and sbi's own NPE trainer are skipped by the suite at this size.
6. **At 32 targets the flow rows win, and the default was not training one.** The first
   table of `joint_nuisance_d32` (4,000 rows) had no flow rows, because they did not
   finish, and read as "simple models win": Gaussian marginals with a Gaussian copula 5.8
   nats from the oracle, the default 10.6, a hand-written Gaussian MLP 13.0. With every
   row (section 4.4) the 3-flow ensemble is at 2.8 and a single flow head at 4.4. The
   default trained no flow head above 16 targets; with that limit at 32 (library
   `6dcd066`) it is at 3.3, second of 24. Its Sklar member still chooses mixture
   marginals there, which cost about 0.1 nats per target against Gaussian ones
   (`adapter_MixtureMarginals` 11.5 against `adapter_GaussianMarginals` 5.8).
7. **Small real sets are the weak spot of the single split.** On `mt_enb` (410 training
   rows) the default is at 2.22 nats against 1.59 for the 3-flow ensemble row; reproduced
   locally, single flow members range over 1.7 to 2.7 nats across seeds in both
   implementations, and mixing three gains about 0.35. On `mt_jura` (193 rows) the
   estimator calibrates regions on 19 rows and the realised coverage ranges from 0.71 to
   0.99 over seeds (0.72 to 0.89 in this run). Cross-fitting (`JointRegressor(cv=K)`,
   added after these runs; row `tr_JointRegressor_cv5`, section 4.2, three seeds) gives
   coverage of 0.96 to 0.99 on both sets against 0.75 to 1.00 and 0.86 to 0.93 for the
   single split, so it is steadier and conservative, with regions of the same median
   size; its log score is better by 0.14 and 0.21 nats on average, which is inside the
   spread across seeds on `mt_jura` and about the size of it on `mt_enb`. Four local
   seeds showed no log-score gain. On `mt_enb` the 3-flow ensemble row stays ahead (1.91
   against 2.22).
8. **Foundation-model marginals joined by the dependence ladder (`fm_multitarget`).** On
   `mt_scm20d` (4,800 rows, 16 targets) KumoTabular marginals with the ladder's choice
   have a negative log density of -8.37 against -7.58 for the same marginals taken as
   independent, -1.57 for a conditional spline flow trained from scratch and +1.79 for a
   mixture density network. On `mt_rf1` (8 targets) the same comparison reads -28.4,
   -27.3, -14.8 and -13.1. On the two small sets (2 and 3 targets, score correlations of
   0.06 to 0.25) the ladder mostly keeps independence and dependence adds nothing
   measurable.

## 2. What these runs changed in the library

| Finding | Change | Effect |
|:--|:--|:--|
| Quantile-grid ladder rows 1.3 to 1.7 nats from the oracle with a standard error of 0.38 on `joint_gauss_xcorr` (a few rows at -100 nats) | Tail scales of `QuantileMarginals`, `SampleMarginals`, `BinnedMarginals` floored relative to a Gaussian-matched tail (`1b50009`) | The same rows are at 0.53 to 0.85 with standard errors of 0.03 to 0.05 |
| A hand-written Gaussian MLP on 85% of the rows ahead of the estimator's Gaussian head (0.33 against 0.41) | Default hold-out 10% / 5% / 10% instead of 15% / 10% / 15% (`1b50009`) | Gaussian head 0.36 against 0.35 for the MLP |
| The 3-flow `DensityEnsemble` row ahead of the default on four of five datasets | `method="auto"` trains three copies of each network head (`40062c7`) | Default 0.28, 0.49, 0.33, 0.38 before; 0.20, 0.34, 0.24, 0.30 after |
| `adapter_SampleMarginals` 1.3 nats above the quantile grid it is drawn from | `SampleMarginals` keeps `round(2 sqrt(S))` knots (`7a39b70`, after the tabular run) | Not in these tables; measured bias per target -0.42 before, -0.08 after at 200 draws |
| `mt_rf1`: the default and its Gaussian head raised `linalg.cholesky: not positive-definite` | Jittered Cholesky in `GaussianJoint` and `MahalanobisScore` (`3c11d77`) | Both rows run in the re-run |
| `mt_rf1`: one test row with a feature 178 standard deviations out; log densities of -1e11 | `JointRegressor(clip_features=True)` clamps features to the training range (`3c11d77`) | Mixture head 30.4 before, 9.8 after; Sklar 54.0 and 7.3; the default 6.9. The suite's hand-written rows have no clamp and still explode on that row (`torch_MVN_MLP` 2e23, quantile ladder 2,175, copula spline 1,975) |
| `density_parity`: the default second to sbi's NSF on `california_housing` (0.180 against 0.122) and `mt_rf1` (-16.76 against -17.13) on library `40062c7` | None aimed at it; re-run on `8d64ef0` | 0.135 and -17.75; every other row, and the default on the other sets, reproduce to three decimals. The feature clamp (`3c11d77`) is the likely cause; not isolated |
| Evaluation dominated by draws: 80 minutes for the default at 8 targets, flow rows not finishing at 16 and 32 | Each conditioner unit and each target's spline evaluated once per draw; Monte Carlo moments kept per predictive; Gaussian-mixture quantiles in closed Gaussian form (`a5c0d71`) | Section 4.4: the 8-target job from 12,455 s to 1,319 s, the default's evaluation from 4,795 s to 244 s; the 16- and 32-target jobs finish with every row |
| The default trained no flow head above 16 targets, and at 32 the flow rows are the best | `method="auto"` trains its flow head up to 32 targets (`6dcd066`) | Default on `joint_nuisance_d32`: 10.6 to 3.3 nats from the oracle, energy score 2.701 to 2.578 (oracle 2.561); fit 51 s to 155 s, evaluation in this suite 246 s to 1,136 s |
| Small samples (finding 7) | `JointRegressor(cv=K)`: cross-fitted fold models, cross-conformal regions (after these runs) | Coverage range over seeds 0.75-0.97 to 0.92-0.96 on `mt_jura`; proven guarantee 1 - 2 alpha, not 1 - alpha |

Tried and not adopted: coupling spline flows (`passes=2`) instead of autoregressive ones,
to make sampling cheaper at many targets. At 8 targets they sample 1.8 to 3.3 times faster
and are 0.35 to 0.45 nats worse; at 3 and 4 targets there is no consistent difference.
A likelihood term added to the pinball loss of the quantile engine made its marginals
worse (0.70 to 1.0 nats against 0.32).

## 3. Open problems

- **Cost at many targets** (section 4.4): after the sampling changes the 32-target job
  takes an hour with every row and the 16-target one 1.7 hours, of which one hour is the
  fit of `ngboost_MVN`. With its flow head the default's evaluation in this suite takes
  19 minutes at 32 targets (six scores on 2,000 rows). Beyond 32 targets nothing has
  been measured, and the default trains no flow head there.
- **Marginals at many targets**: the default's Sklar member chooses mixture marginals at
  32 targets where Gaussian ones are 0.1 nats per target better (finding 6).
- **Energy score on `mt_scm20d`**: the default is second on log score and behind every
  quantile-marginal row and engression on the energy score (275.9 against 234 to 256
  and 220.5); not diagnosed.
- **Fit time of the default at scale**: 95 minutes on a million rows with one copy per
  head; three copies are now the default.
- **Small samples**: finding 7; cross-fitting steadies coverage but not density.
- **`marginal_ratio` training time**: `MarginalRatioEstimator` takes 340 to 670 s where
  sbi's NRE-C takes 40 to 100 s at the same accuracy on the linear designs.
- **Coverage on `joint_nuisance_d8`**: 0.878 at a nominal 0.90 for the default's full
  region (about two standard errors low); to be checked over seeds.
- **Repeated target values**: section 4.3. The suite should report a jittered log score
  next to the raw one. The library has no model for atoms (a censoring cap, rounding),
  which is what such targets call for; a continuous density can only spike on them.
- **pzflow on sample scores**: best energy score on `mt_scm20d` and `mt_jura` and best
  variogram score on `mt_scm20d`, with poor densities; not diagnosed.

## 4. Tables

**joint_regression, synthetic designs: test log-score gap to the oracle (nats per row; lower is better)**

| Method | joint_gauss_xcorr | joint_heavy_tail | joint_missing | joint_nongauss | joint_nuisance_d32 | joint_nuisance_d8 |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| tr_JointRegressor_auto | 0.196 | 0.337 | 0.244 | 0.295 | 10.597 | 0.661 |
| tr_JointRegressor_gaussian | 0.362 | 1.407 | 0.348 | 0.739 | 15.287 | 1.525 |
| tr_JointRegressor_mixture | 0.368 | 0.904 | 0.438 | 0.514 | 24.740 | 1.018 |
| tr_JointRegressor_flow | 0.352 | 0.604 | 0.534 | 0.447 | – | 1.167 |
| tr_JointRegressor_sklar | 0.437 | 0.670 | 0.595 | 0.484 | 11.831 | 2.315 |
| tr_JointRegressor_energy | – | – | – | – | – | – |
| adapter_DensityEnsemble | 0.270 | 0.357 | 0.422 | 0.270 | – | 0.791 |
| adapter_CopulaSpline | 0.324 | 0.624 | 0.344 | 0.656 | 10.207 | 1.507 |
| torch_MVN_MLP | 0.350 | 1.250 | 0.456 | 0.766 | 13.029 | 1.474 |
| ngboost_MVN | 1.103 | 1.889 | 1.230 | 0.889 | – | 6.633 |
| engression | – | – | – | – | – | – |
| baseline_UnconditionalGaussian | 3.168 | 3.132 | 3.157 | 1.685 | 19.150 | 10.106 |

**joint_regression, synthetic designs: energy score (oracle in the first row)**

| Method | joint_gauss_xcorr | joint_heavy_tail | joint_missing | joint_nongauss | joint_nuisance_d32 | joint_nuisance_d8 |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| oracle_truth | 0.398 | 0.799 | 0.387 | 839.757 | 2.561 | 1.350 |
| tr_JointRegressor_auto | 0.410 | 0.820 | 0.405 | 860.191 | 2.701 | 1.378 |
| tr_JointRegressor_gaussian | 0.421 | 0.872 | 0.411 | 874.893 | 3.656 | 1.400 |
| tr_JointRegressor_mixture | 0.422 | 0.850 | 0.414 | 871.978 | 2.630 | 1.397 |
| tr_JointRegressor_flow | 0.421 | 0.840 | 0.414 | 877.215 | – | 1.393 |
| tr_JointRegressor_sklar | 0.428 | 0.840 | 0.419 | 872.624 | 2.660 | 1.425 |
| tr_JointRegressor_energy | 0.419 | 0.823 | 0.405 | 870.933 | 2.594 | 1.409 |
| adapter_DensityEnsemble | 0.415 | 0.823 | 0.406 | 852.664 | – | 1.375 |
| adapter_CopulaSpline | 0.421 | 0.838 | 0.407 | 880.783 | 2.736 | 1.379 |
| torch_MVN_MLP | 0.419 | 0.867 | 0.417 | 871.599 | 3.040 | 1.377 |
| ngboost_MVN | 0.519 | 1.043 | 0.515 | 897.726 | – | 1.758 |
| engression | 0.418 | 0.816 | 0.408 | 858.100 | 2.595 | 1.403 |
| baseline_UnconditionalGaussian | 1.169 | 1.652 | 1.147 | 1180.242 | 5.105 | 2.807 |

**joint_regression, synthetic designs: coverage of the 90% conformal region (default score) and median log volume**

| Method | joint_gauss_xcorr | joint_heavy_tail | joint_missing | joint_nongauss | joint_nuisance_d32 | joint_nuisance_d8 |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| tr_JointRegressor_auto | 0.905 / 0.86 | 0.893 / 3.92 | 0.902 / 0.85 | 0.915 / 23.70 | 0.891 / 4.24 | 0.878 / 1.56 |
| tr_JointRegressor_gaussian | 0.887 / 0.94 | 0.913 / 4.43 | 0.889 / 0.84 | 0.911 / 24.14 | 0.880 / 8.55 | 0.859 / 2.31 |
| tr_JointRegressor_mixture | 0.896 / 0.96 | 0.910 / 4.43 | 0.904 / 1.00 | 0.905 / 23.91 | 0.913 / 22.37 | 0.884 / 1.96 |
| tr_JointRegressor_flow | 0.909 / 1.11 | 0.908 / 4.34 | 0.919 / 1.25 | 0.897 / 23.72 | – / – | 0.856 / 1.88 |
| tr_JointRegressor_sklar | 0.904 / 1.10 | 0.875 / 4.08 | 0.898 / 1.18 | 0.913 / 23.88 | 0.900 / 6.62 | 0.891 / 3.64 |
| tr_JointRegressor_energy | 0.896 / 1.24 | 0.904 / 4.26 | 0.902 / 1.23 | 0.918 / 24.43 | 0.919 / – | 0.905 / 7.45 |

**joint_regression, dependence ladder on quantile-network marginals: log-score gap to the oracle (chosen rung in the last row)**

| Rung | joint_gauss_xcorr | joint_heavy_tail | joint_missing | joint_nongauss | joint_nuisance_d32 | joint_nuisance_d8 |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| ladder_Independence | 0.853 | 0.959 | 0.829 | 0.708 | 35.551 | 7.979 |
| ladder_AffineIndependence | 0.844 | 0.953 | 0.831 | 0.704 | 35.519 | 7.976 |
| ladder_GaussianCopula | 0.773 | 0.775 | 0.737 | 0.705 | 7.854 | 2.468 |
| ladder_AffineGaussianCopula | 0.757 | 0.767 | 0.742 | 0.702 | 7.958 | 2.497 |
| ladder_ConditionalGaussianCopula | 0.527 | 0.768 | 0.622 | 0.698 | 8.124 | 2.318 |
| ladder_MixtureDependence | 0.598 | 0.692 | 0.640 | 0.521 | 26.886 | 2.375 |
| ladder_FlowDependence | 0.576 | 0.688 | 0.669 | 0.464 | – | 2.411 |
| adapter_MixtureMarginals | 0.540 | 0.722 | 0.693 | 0.620 | 11.542 | 3.031 |
| chosen by the gate | ConditionalGaussianCopula | GaussianCopula | ConditionalGaussianCopula | FlowDependence | GaussianCopula | ConditionalGaussianCopula |

**joint_regression: what the default chose**

| Design | stacking weights | marginal engine | dependence rung | fit s |
|:--|:-:|:-:|:-:|:-:|
| joint_gauss_xcorr | {'gaussian': 0.4348, 'mixture': 0.0867, 'sklar': 0.0001, 'flow': 0.4784} | mixture | conditional_gaussian_copula | 35 |
| joint_heavy_tail | {'gaussian': 0.0, 'mixture': 0.1758, 'sklar': 0.0109, 'flow': 0.8133} | quantile | conditional_mixture | 30 |
| joint_missing | {'gaussian': 0.6901, 'mixture': 0.3099} | None | None | 19 |
| joint_nongauss | {'gaussian': 0.0, 'mixture': 0.1429, 'sklar': 0.0223, 'flow': 0.8348} | mixture | conditional_mixture | 30 |
| joint_nuisance_d32 | {'gaussian': 0.3044, 'mixture': 0.0368, 'sklar': 0.6588} | mixture | gaussian_copula | 51 |
| joint_nuisance_d8 | {'gaussian': 0.2421, 'mixture': 0.3682, 'sklar': 0.0, 'flow': 0.3897} | quantile | conditional_gaussian_copula | 94 |
| mt_enb | {'gaussian': 0.0, 'mixture': 0.0008, 'sklar': 0.0, 'flow': 0.9992} | mixture | independence | 19 |
| mt_jura | {'gaussian': 0.1309, 'mixture': 0.0, 'sklar': 0.0, 'flow': 0.8691} | mixture | independence | 3 |
| mt_rf1 | {'gaussian': 0.0041, 'mixture': 0.0993, 'sklar': 0.874, 'flow': 0.0226} | mixture | affine_gaussian_copula | 216 |

**joint_regression, nuisance designs (2 targets of interest): log-score gap of the interest marginal to the oracle**

| Method | joint_nuisance_d32 | joint_nuisance_d8 |
|:--|:-:|:-:|
| oracle_truth | 0.000 | 0.000 |
| tr_JointRegressor_auto | 0.181 | – |
| tr_JointRegressor_gaussian | 0.679 | 0.207 |
| tr_JointRegressor_mixture | 0.219 | 0.149 |
| tr_JointRegressor_sklar | 0.139 | 0.353 |
| tr_JointRegressor_energy | – | – |
| ladder_GaussianCopula | 0.139 | 0.351 |
| adapter_GaussianMarginals | 0.067 | 0.263 |
| adapter_CopulaSpline | 0.206 | 0.238 |
| torch_MVN_MLP | – | – |
| engression | – | – |

**joint_regression, nuisance designs: 90% region for the interest pair, coverage / median log volume**

| Method | joint_nuisance_d32 | joint_nuisance_d8 |
|:--|:-:|:-:|
| oracle_truth | 0.905 / 2.07 | 0.893 / 0.05 |
| tr_JointRegressor_auto | 0.922 / 2.36 | 0.894 / 0.48 |
| tr_JointRegressor_gaussian | 0.906 / 2.71 | 0.913 / 0.35 |
| tr_JointRegressor_mixture | 0.932 / 2.28 | 0.909 / 0.30 |
| tr_JointRegressor_sklar | 0.928 / 2.31 | 0.894 / 0.64 |
| tr_JointRegressor_energy | 0.904 / 2.42 | 0.901 / 0.66 |
| ladder_GaussianCopula | 0.924 / 2.34 | 0.876 / 0.59 |
| adapter_GaussianMarginals | 0.921 / 2.19 | 0.902 / 0.30 |
| adapter_CopulaSpline | 0.908 / 2.29 | 0.901 / 0.28 |
| torch_MVN_MLP | 0.898 / 2.77 | 0.912 / 0.54 |
| engression | 0.928 / 2.46 | 0.905 / 0.80 |

**joint_regression, nuisance designs: projection of the full region onto the interest pair, coverage / median log volume**

| Method | joint_nuisance_d32 | joint_nuisance_d8 |
|:--|:-:|:-:|
| oracle_truth | 1.000 / 4.27 | 0.998 / 1.13 |
| tr_JointRegressor_auto | 1.000 / 4.25 | 0.997 / 1.22 |
| tr_JointRegressor_gaussian | 1.000 / 5.26 | 1.000 / 1.50 |
| tr_JointRegressor_mixture | 1.000 / 3.77 | 0.998 / 1.37 |
| tr_JointRegressor_sklar | 1.000 / 4.38 | 0.998 / 1.66 |
| tr_JointRegressor_energy | 1.000 / 7.59 | 1.000 / 2.72 |
| ladder_GaussianCopula | 1.000 / 4.24 | 0.997 / 1.56 |
| adapter_GaussianMarginals | 1.000 / 4.43 | 0.993 / 1.25 |
| adapter_CopulaSpline | 1.000 / 4.59 | 0.997 / 1.43 |
| torch_MVN_MLP | 1.000 / 5.24 | 0.999 / 1.55 |
| engression | 1.000 / 7.82 | 0.998 / 1.96 |

**joint_regression, real datasets: test negative log density (lower is better)**

| Method | mt_enb | mt_jura | mt_rf1 |
|:--|:-:|:-:|:-:|
| tr_JointRegressor_auto | 2.222 | 6.024 | 6.919 |
| tr_JointRegressor_gaussian | 3.137 | 7.125 | 11.810 |
| tr_JointRegressor_mixture | 3.218 | 6.837 | 9.823 |
| tr_JointRegressor_flow | 2.682 | 6.145 | 11.391 |
| tr_JointRegressor_sklar | 3.529 | 6.281 | 7.313 |
| tr_JointRegressor_energy | – | – | – |
| adapter_DensityEnsemble | 1.594 | 5.968 | 10.063 |
| adapter_CopulaSpline | 2.661 | 6.199 | 1974.924 |
| torch_MVN_MLP | 3.472 | 8.304 | 2.0e23 |
| ngboost_MVN | 2.985 | 10.937 | 21.020 |
| engression | – | – | – |
| baseline_UnconditionalGaussian | 5.946 | 8.208 | 28.929 |

**joint_regression, real datasets: energy score**

| Method | mt_enb | mt_jura | mt_rf1 |
|:--|:-:|:-:|:-:|
| tr_JointRegressor_auto | 1.219 | 4.153 | 3.058 |
| tr_JointRegressor_gaussian | 1.821 | 5.478 | 7.128 |
| tr_JointRegressor_mixture | 1.917 | 4.193 | 4.793 |
| tr_JointRegressor_flow | 1.439 | 4.606 | 4.694 |
| tr_JointRegressor_sklar | 1.948 | 4.101 | 3.187 |
| tr_JointRegressor_energy | 2.310 | 4.761 | 3.635 |
| adapter_DensityEnsemble | 0.887 | 3.979 | 3.492 |
| adapter_CopulaSpline | 1.522 | 3.948 | 10.625 |
| torch_MVN_MLP | 2.088 | 5.779 | 17.536 |
| ngboost_MVN | 1.231 | 4.892 | 11767.116 |
| engression | 2.031 | 4.777 | 4.579 |
| baseline_UnconditionalGaussian | 8.441 | 9.898 | 62.329 |

**joint_regression, real datasets: coverage of the 90% conformal region / median log volume**

| Method | mt_enb | mt_jura | mt_rf1 |
|:--|:-:|:-:|:-:|
| tr_JointRegressor_auto | 0.929 / 2.72 | 0.806 / 5.57 | 0.900 / 7.81 |
| tr_JointRegressor_gaussian | 0.935 / 2.98 | 0.875 / 6.40 | 0.908 / 12.35 |
| tr_JointRegressor_mixture | 0.909 / 3.17 | 0.861 / 6.16 | 0.920 / 10.92 |
| tr_JointRegressor_flow | 0.883 / 2.48 | 0.722 / 4.98 | 0.900 / 12.24 |
| tr_JointRegressor_sklar | 0.916 / 3.80 | 0.819 / 5.50 | 0.910 / 8.48 |
| tr_JointRegressor_energy | 0.961 / 4.85 | 0.889 / 7.28 | 0.891 / 16.55 |


**marginal_ratio: log-score gap to the exact marginal posterior (nats)**

| Method | mr_linear_p4 | mr_linear_p16 | mr_linear_p64 | mr_linear_p256 | mr_nonlinear_p16 |
|:--|:-:|:-:|:-:|:-:|:-:|
| tr_MarginalRatioEstimator | 0.002 | 0.001 | -0.001 | 0.001 | 0.010 |
| tr_JointRatio | – | – | – | – | – |
| tr_JointRegressor | 0.001 | 0.004 | 0.002 | 0.004 | 0.008 |
| tr_JointRegressor_full | – | – | – | – | – |
| sbi_NPE | 0.020 | 0.026 | 0.012 | 0.018 | 0.029 |
| sbi_NRE_C | 0.015 | 0.003 | 0.007 | 0.002 | 0.023 |

**marginal_ratio: energy distance to exact posterior draws (oracle floor in the first row)**

| Method | mr_linear_p4 | mr_linear_p16 | mr_linear_p64 | mr_linear_p256 | mr_nonlinear_p16 |
|:--|:-:|:-:|:-:|:-:|:-:|
| oracle_exact | 0.018 | 0.018 | 0.018 | 0.018 | 0.017 |
| tr_MarginalRatioEstimator | 0.022 | 0.021 | 0.020 | 0.019 | 0.022 |
| tr_JointRatio | 0.029 | 0.042 | 0.051 | 0.044 | 0.052 |
| tr_JointRegressor | 0.018 | 0.018 | 0.018 | 0.019 | 0.020 |
| tr_JointRegressor_full | 0.019 | 0.018 | – | – | 0.023 |
| sbi_NPE | 0.020 | 0.021 | 0.020 | 0.020 | 0.021 |
| sbi_NRE_C | 0.023 | 0.021 | 0.024 | 0.022 | 0.029 |

**marginal_ratio: effective sample size, median / minimum (of 16,384 prior draws), and normalisation (median)**

| Method | mr_linear_p4 | mr_linear_p16 | mr_linear_p64 | mr_linear_p256 | mr_nonlinear_p16 |
|:--|:-:|:-:|:-:|:-:|:-:|
| tr_MarginalRatioEstimator | 3200 / 34, Z 1.03 | 6215 / 30, Z 0.97 | 6744 / 86, Z 1.00 | 7322 / 146, Z 0.99 | 7352 / 6, Z 1.02 |
| tr_JointRatio | 782 / 7, Z 1.05 | 254 / 2, Z 1.05 | 187 / 1, Z 0.90 | 222 / 2, Z 0.97 | 296 / 1, Z 0.97 |
| sbi_NRE_C | 3320 / 51, Z 0.99 | 6144 / 68, Z 1.07 | 7051 / 252, Z 1.00 | 7506 / 233, Z 1.00 | 7404 / 1, Z 0.99 |

**marginal_ratio: coverage of the 90% conformal region / log volume**

| Method | mr_linear_p4 | mr_linear_p16 | mr_linear_p64 | mr_linear_p256 | mr_nonlinear_p16 |
|:--|:-:|:-:|:-:|:-:|:-:|
| oracle_exact | 0.900 / 1.05 | 0.900 / 1.75 | 0.897 / 1.81 | 0.900 / 1.87 | 0.888 / 1.71 |
| tr_MarginalRatioEstimator | 0.904 / 1.05 | 0.895 / 1.74 | 0.893 / 1.82 | 0.901 / 1.88 | 0.892 / 1.69 |
| tr_JointRatio | 0.897 / 1.31 | 0.904 / 2.00 | 0.895 / 2.07 | 0.911 / 2.17 | 0.879 / 1.99 |
| tr_JointRegressor | 0.902 / 1.07 | 0.894 / 1.74 | 0.897 / 1.82 | 0.898 / 1.88 | 0.899 / 1.72 |
| tr_JointRegressor_full | 0.911 / 1.29 | 0.921 / 2.00 | – / – | – / – | 0.870 / 1.98 |
| sbi_NPE | 0.892 / 1.05 | 0.897 / 1.75 | 0.901 / 1.87 | 0.905 / 1.93 | 0.885 / 1.72 |
| sbi_NRE_C | 0.901 / 1.08 | 0.905 / 1.76 | 0.902 / 1.82 | 0.899 / 1.87 | 0.884 / 1.71 |

**marginal_ratio: training time (s)**

| Method | mr_linear_p4 | mr_linear_p16 | mr_linear_p64 | mr_linear_p256 | mr_nonlinear_p16 |
|:--|:-:|:-:|:-:|:-:|:-:|
| tr_MarginalRatioEstimator | 466 | 509 | 342 | 469 | 666 |
| tr_JointRatio | 598 | 469 | 371 | 771 | 635 |
| tr_JointRegressor | 187 | 166 | 149 | 167 | 227 |
| tr_JointRegressor_full | 226 | 380 | – | – | 480 |
| sbi_NPE | 140 | 69 | 84 | 88 | 98 |
| sbi_NRE_C | 101 | 57 | 60 | 40 | 59 |



Run `release_20261126_1910`, library `8d64ef0`. `california_housing` and `mt_rf1` have
repeated target values: read their log scores with section 4.3.

**density_parity: NLL on standardised targets (lower is better)**

| Method | california_housing | energy_efficiency | mt_enb | mt_jura | mt_rf1 | mt_scm20d |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| torchregress_JointRegressor | 0.135 | -2.832 | -2.879 | 1.413 | -17.750 | -3.340 |
| pzflow_NSF | 0.263 | -2.484 | -2.640 | 2.888 | -5.457 | -0.463 |
| sbi_MAF | 0.550 | -1.484 | -1.233 | 2.351 | -13.695 | -1.629 |
| sbi_MDN | 0.287 | -1.286 | -1.482 | 1.824 | 74.347 | 0.230 |
| sbi_NPE_NSF | 0.227 | -1.563 | -1.735 | 1.808 | -7.417 | -0.346 |
| sbi_NSF | 0.122 | -1.171 | -1.302 | 2.034 | -17.125 | -2.149 |
| sbi_zuko_MAF | 0.503 | -1.375 | -1.756 | 2.203 | 2630.658 | -0.199 |
| sbi_zuko_NSF | 0.184 | -1.505 | -1.176 | 1.844 | -15.974 | -2.456 |
| torchregress_BPF | 0.291 | -1.575 | -2.372 | 1.427 | -14.649 | -2.824 |
| torchregress_CFM | – | – | – | – | – | – |
| torchregress_CopulaSpline | 0.254 | -0.993 | -1.347 | 1.739 | – | -0.631 |
| torchregress_MAF | 0.563 | -1.558 | -1.556 | 2.022 | 270.247 | -1.486 |
| torchregress_MDN | 0.278 | -1.694 | -0.751 | 2.091 | 487.672 | 0.753 |
| torchregress_NFM | 0.599 | 0.526 | 0.600 | 2.429 | 1.562 | 6.066 |
| torchregress_NSF | 0.262 | -1.233 | -1.648 | 1.572 | -15.048 | -2.540 |
| torchregress_cINN | 0.563 | -1.462 | -1.593 | 1.814 | 31.580 | -1.016 |

**density_parity: ES on standardised targets (lower is better)**

| Method | california_housing | energy_efficiency | mt_enb | mt_jura | mt_rf1 | mt_scm20d |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| torchregress_JointRegressor | 0.209 | 0.099 | 0.116 | 0.537 | 0.089 | 0.905 |
| pzflow_NSF | 0.224 | 0.163 | 0.147 | 0.516 | 0.466 | 0.804 |
| sbi_MAF | 0.243 | 0.143 | 0.180 | 0.825 | 0.106 | 0.939 |
| sbi_MDN | 0.231 | 0.223 | 0.215 | 0.598 | 0.191 | 1.324 |
| sbi_NPE_NSF | 0.233 | 0.223 | 0.216 | 0.565 | 0.468 | 1.233 |
| sbi_NSF | 0.222 | 0.247 | 0.237 | 0.663 | 0.098 | 0.898 |
| sbi_zuko_MAF | 0.244 | 0.159 | 0.146 | 0.666 | 0.145 | 1.098 |
| sbi_zuko_NSF | 0.229 | 0.208 | 0.216 | 0.602 | 0.114 | 0.914 |
| torchregress_BPF | 0.229 | 0.151 | 0.102 | 0.555 | 0.100 | 0.920 |
| torchregress_CFM | 0.252 | 0.188 | 0.209 | 0.728 | 0.246 | 0.999 |
| torchregress_CopulaSpline | 0.240 | 0.214 | 0.199 | 0.589 | 0.117 | 1.121 |
| torchregress_MAF | 0.241 | 0.154 | 0.160 | 0.643 | 0.143 | 0.959 |
| torchregress_MDN | 0.229 | 0.188 | 0.247 | 0.673 | 0.222 | 1.431 |
| torchregress_NFM | 0.249 | 0.238 | 0.253 | 0.603 | 0.455 | 1.074 |
| torchregress_NSF | 0.238 | 0.212 | 0.184 | 0.578 | 0.146 | 0.974 |
| torchregress_cINN | 0.241 | 0.160 | 0.148 | 0.561 | 0.160 | 0.972 |

**density_parity: variogram score (lower is better)**

| Method | california_housing | energy_efficiency | mt_enb | mt_jura | mt_rf1 | mt_scm20d |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| torchregress_JointRegressor | – | 0.009 | 0.009 | 0.327 | 0.123 | 5.941 |
| pzflow_NSF | – | 0.010 | 0.012 | 0.333 | 1.062 | 5.483 |
| sbi_MAF | – | 0.012 | 0.016 | 0.375 | 0.118 | 6.322 |
| sbi_MDN | – | 0.023 | 0.022 | 0.394 | 0.337 | 8.934 |
| sbi_NPE_NSF | – | 0.019 | 0.017 | 0.344 | 1.004 | 8.152 |
| sbi_NSF | – | 0.022 | 0.019 | 0.376 | 0.117 | 5.982 |
| sbi_zuko_MAF | – | 0.016 | 0.015 | 0.378 | 0.270 | 7.329 |
| sbi_zuko_NSF | – | 0.021 | 0.024 | 0.381 | 0.144 | 6.136 |
| torchregress_BPF | – | 0.014 | 0.010 | 0.337 | 0.116 | 6.033 |
| torchregress_CFM | – | 0.031 | 0.037 | 0.479 | 0.455 | 7.311 |
| torchregress_CopulaSpline | – | 0.021 | 0.018 | 0.361 | 0.161 | 7.426 |
| torchregress_MAF | – | 0.015 | 0.014 | 0.371 | 0.196 | 6.374 |
| torchregress_MDN | – | 0.015 | 0.024 | 0.387 | 0.465 | 8.936 |
| torchregress_NFM | – | 0.097 | 0.107 | 0.372 | 1.476 | 10.119 |
| torchregress_NSF | – | 0.021 | 0.021 | 0.358 | 0.220 | 6.391 |
| torchregress_cINN | – | 0.013 | 0.015 | 0.336 | 0.249 | 6.619 |

**density_parity: coverage of the 90% highest-density region from the model's own draws (no conformal step)**

| Method | california_housing | energy_efficiency | mt_enb | mt_jura | mt_rf1 | mt_scm20d |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| torchregress_JointRegressor | 0.909 | 0.961 | 0.942 | 0.931 | 0.946 | 0.870 |
| pzflow_NSF | 0.843 | 0.857 | 0.883 | 0.444 | 0.896 | 0.326 |
| sbi_MAF | 0.900 | 0.896 | 0.896 | 0.889 | 0.887 | 0.719 |
| sbi_MDN | 0.860 | 0.944 | 0.968 | 0.875 | 0.915 | 0.755 |
| sbi_NPE_NSF | 0.893 | 0.948 | 0.890 | 0.861 | 0.918 | 0.751 |
| sbi_NSF | 0.885 | 0.913 | 0.922 | 0.889 | 0.903 | 0.603 |
| sbi_zuko_MAF | 0.899 | 0.818 | 0.877 | 0.847 | 0.910 | 0.810 |
| sbi_zuko_NSF | 0.880 | 0.957 | 0.955 | 0.806 | 0.934 | 0.725 |
| torchregress_BPF | 0.871 | 0.874 | 0.890 | 0.792 | 0.965 | 0.694 |
| torchregress_CFM | – | – | – | – | – | – |
| torchregress_CopulaSpline | 0.900 | 0.835 | 0.877 | 0.764 | – | 0.672 |
| torchregress_MAF | 0.917 | 0.879 | 0.922 | 0.903 | 0.907 | 0.735 |
| torchregress_MDN | 0.867 | 0.931 | 0.890 | 0.875 | 0.928 | 0.772 |
| torchregress_NFM | 0.890 | 1.000 | 1.000 | 0.847 | 0.999 | 0.958 |
| torchregress_NSF | 0.860 | 0.926 | 0.942 | 0.875 | 0.935 | 0.790 |
| torchregress_cINN | 0.917 | 0.913 | 0.857 | 0.903 | 0.913 | 0.717 |

**density_parity: training time (s)**

| Method | california_housing | energy_efficiency | mt_enb | mt_jura | mt_rf1 | mt_scm20d |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| torchregress_JointRegressor | 25 | 16 | 18 | 6 | 331 | 170 |
| pzflow_NSF | 17 | 16 | 16 | 17 | 30 | 281 |
| sbi_MAF | 4 | 2 | 2 | 1 | 27 | 20 |
| sbi_MDN | 4 | 1 | 3 | 1 | 42 | 38 |
| sbi_NPE_NSF | 19 | 4 | 6 | 5 | 36 | 78 |
| sbi_NSF | 23 | 3 | 5 | 2 | 110 | 67 |
| sbi_zuko_MAF | 3 | 2 | 4 | 1 | 30 | 15 |
| sbi_zuko_NSF | 10 | 4 | 3 | 2 | 73 | 90 |
| torchregress_BPF | 33 | 12 | 20 | 4 | 197 | 154 |
| torchregress_CFM | 1 | 0 | 1 | 0 | 4 | 6 |
| torchregress_CopulaSpline | 3 | 1 | 3 | 1 | 44 | 16 |
| torchregress_MAF | 5 | 2 | 2 | 1 | 38 | 29 |
| torchregress_MDN | 4 | 2 | 1 | 0 | 32 | 32 |
| torchregress_NFM | 4 | 2 | 2 | 2 | 12 | 28 |
| torchregress_NSF | 9 | 3 | 3 | 1 | 53 | 52 |
| torchregress_cINN | 5 | 3 | 3 | 1 | 30 | 18 |

**fm_multitarget / mt_enb: NLL**

| Row | KumoTabular | LightGBM | TabFM | TabICL | TabularMLP |
|:--|:-:|:-:|:-:|:-:|:-:|
| Indep | – | – | – | – | – |
| GaussCopula | – | – | – | – | – |
| tr_Sklar+Independence | -4.245 | -1.868 | – | -3.579 | -1.922 |
| tr_Sklar+GaussianCopula | -4.240 | -1.859 | – | -3.585 | -1.930 |
| tr_Sklar+MixtureDependence | -4.255 | -2.166 | – | -3.514 | -2.611 |
| tr_Sklar+FlowDependence | -4.242 | -2.233 | – | -3.629 | -2.648 |
| tr_Sklar+LadderSelected | -4.240 | -1.868 | – | -3.579 | -2.477 |

**fm_multitarget / mt_enb: ES**

| Row | KumoTabular | LightGBM | TabFM | TabICL | TabularMLP |
|:--|:-:|:-:|:-:|:-:|:-:|
| Indep | 0.034 | 0.077 | 0.045 | 0.079 | 0.102 |
| GaussCopula | 0.034 | 0.076 | 0.044 | 0.077 | 0.102 |
| tr_Sklar+Independence | 0.034 | 0.076 | – | 0.077 | 0.101 |
| tr_Sklar+GaussianCopula | 0.034 | 0.075 | – | 0.077 | 0.101 |
| tr_Sklar+MixtureDependence | 0.034 | 0.079 | – | 0.078 | 0.096 |
| tr_Sklar+FlowDependence | 0.034 | 0.078 | – | 0.076 | 0.094 |
| tr_Sklar+LadderSelected | 0.034 | 0.076 | – | 0.077 | 0.095 |

**fm_multitarget / mt_enb: Coverage90_region**

| Row | KumoTabular | LightGBM | TabFM | TabICL | TabularMLP |
|:--|:-:|:-:|:-:|:-:|:-:|
| Indep | 0.864 | 0.896 | 0.877 | 0.942 | 0.909 |
| GaussCopula | 0.883 | 0.877 | 0.883 | 0.929 | 0.857 |
| tr_Sklar+Independence | 0.857 | 0.877 | – | 0.916 | 0.909 |
| tr_Sklar+GaussianCopula | 0.870 | 0.896 | – | 0.922 | 0.890 |
| tr_Sklar+MixtureDependence | 0.890 | 0.942 | – | 0.864 | 0.929 |
| tr_Sklar+FlowDependence | 0.877 | 0.948 | – | 0.903 | 0.942 |
| tr_Sklar+LadderSelected | 0.870 | 0.877 | – | 0.916 | 0.922 |

**fm_multitarget / mt_enb: chosen rung and mean absolute score correlation**

| Base | chosen rung | score correlation |
|:--|:-:|:-:|
| KumoTabular | GaussianCopula | 0.153 |
| LightGBM | Independence | 0.121 |
| TabFM | None | – |
| TabICL | Independence | 0.061 |
| TabularMLP | ConditionalGaussianCopula | 0.251 |

**fm_multitarget / mt_enb: joint neural references**

| Row | NLL | ES |
|:--|:-:|:-:|
| torchregress_NSF | -0.999 | 0.236 |
| torchregress_MDN | -1.194 | 0.215 |

**fm_multitarget / mt_jura: NLL**

| Row | KumoTabular | LightGBM | TabFM | TabICL | TabularMLP |
|:--|:-:|:-:|:-:|:-:|:-:|
| Indep | – | – | – | – | – |
| GaussCopula | – | – | – | – | – |
| tr_Sklar+Independence | 0.738 | 2.842 | – | 0.865 | 1.665 |
| tr_Sklar+GaussianCopula | 0.737 | 2.841 | – | 0.860 | 1.665 |
| tr_Sklar+MixtureDependence | 0.842 | 2.281 | – | 0.940 | 1.644 |
| tr_Sklar+FlowDependence | 0.738 | 2.305 | – | 0.865 | 1.574 |
| tr_Sklar+LadderSelected | 0.737 | 2.842 | – | 0.865 | 1.665 |

**fm_multitarget / mt_jura: ES**

| Row | KumoTabular | LightGBM | TabFM | TabICL | TabularMLP |
|:--|:-:|:-:|:-:|:-:|:-:|
| Indep | 0.458 | 0.509 | 0.504 | 0.465 | 0.556 |
| GaussCopula | 0.458 | 0.512 | 0.508 | 0.465 | 0.559 |
| tr_Sklar+Independence | 0.462 | 0.511 | – | 0.469 | 0.554 |
| tr_Sklar+GaussianCopula | 0.462 | 0.511 | – | 0.469 | 0.554 |
| tr_Sklar+MixtureDependence | 0.488 | 0.527 | – | 0.489 | 0.565 |
| tr_Sklar+FlowDependence | 0.458 | 0.528 | – | 0.466 | 0.551 |
| tr_Sklar+LadderSelected | 0.462 | 0.511 | – | 0.469 | 0.554 |

**fm_multitarget / mt_jura: Coverage90_region**

| Row | KumoTabular | LightGBM | TabFM | TabICL | TabularMLP |
|:--|:-:|:-:|:-:|:-:|:-:|
| Indep | 0.972 | 0.958 | 0.847 | 0.986 | 0.958 |
| GaussCopula | 0.958 | 0.958 | 0.889 | 0.958 | 0.917 |
| tr_Sklar+Independence | 0.944 | 0.986 | – | 0.875 | 0.917 |
| tr_Sklar+GaussianCopula | 0.944 | 0.986 | – | 0.875 | 0.917 |
| tr_Sklar+MixtureDependence | 0.972 | 0.917 | – | 0.958 | 0.931 |
| tr_Sklar+FlowDependence | 0.944 | 0.972 | – | 0.875 | 0.917 |
| tr_Sklar+LadderSelected | 0.944 | 0.986 | – | 0.875 | 0.917 |

**fm_multitarget / mt_jura: chosen rung and mean absolute score correlation**

| Base | chosen rung | score correlation |
|:--|:-:|:-:|
| KumoTabular | GaussianCopula | 0.082 |
| LightGBM | Independence | 0.126 |
| TabFM | None | – |
| TabICL | Independence | 0.078 |
| TabularMLP | Independence | 0.085 |

**fm_multitarget / mt_jura: joint neural references**

| Row | NLL | ES |
|:--|:-:|:-:|
| torchregress_NSF | 1.618 | 0.565 |
| torchregress_MDN | 2.091 | 0.671 |

**fm_multitarget / mt_rf1: NLL**

| Row | KumoTabular | LightGBM | TabFM | TabICL | TabularMLP |
|:--|:-:|:-:|:-:|:-:|:-:|
| Indep | – | – | – | – | – |
| GaussCopula | – | – | – | – | – |
| tr_Sklar+Independence | -27.270 | -14.897 | – | -26.149 | -12.527 |
| tr_Sklar+GaussianCopula | -27.270 | -15.204 | – | -26.148 | -12.751 |
| tr_Sklar+MixtureDependence | -28.077 | -15.880 | – | -26.182 | -14.475 |
| tr_Sklar+FlowDependence | -28.429 | -16.672 | – | -26.391 | -14.303 |
| tr_Sklar+LadderSelected | -28.429 | -16.672 | – | -26.391 | -14.647 |

**fm_multitarget / mt_rf1: ES**

| Row | KumoTabular | LightGBM | TabFM | TabICL | TabularMLP |
|:--|:-:|:-:|:-:|:-:|:-:|
| Indep | 0.026 | 0.217 | 0.043 | 0.027 | 0.192 |
| GaussCopula | 0.026 | 0.213 | 0.043 | 0.027 | 0.192 |
| tr_Sklar+Independence | 0.026 | 0.218 | – | 0.027 | 0.193 |
| tr_Sklar+GaussianCopula | 0.026 | 0.210 | – | 0.027 | 0.192 |
| tr_Sklar+MixtureDependence | 0.026 | 0.170 | – | 0.027 | 0.171 |
| tr_Sklar+FlowDependence | 0.026 | 0.111 | – | 0.027 | 0.163 |
| tr_Sklar+LadderSelected | 0.026 | 0.111 | – | 0.027 | 0.186 |

**fm_multitarget / mt_rf1: Coverage90_region**

| Row | KumoTabular | LightGBM | TabFM | TabICL | TabularMLP |
|:--|:-:|:-:|:-:|:-:|:-:|
| Indep | 0.906 | 0.904 | 0.910 | 0.909 | 0.914 |
| GaussCopula | 0.905 | 0.894 | 0.896 | 0.911 | 0.918 |
| tr_Sklar+Independence | 0.913 | 0.892 | – | 0.912 | 0.897 |
| tr_Sklar+GaussianCopula | 0.912 | 0.887 | – | 0.911 | 0.896 |
| tr_Sklar+MixtureDependence | 0.919 | 0.903 | – | 0.888 | 0.893 |
| tr_Sklar+FlowDependence | 0.928 | 0.889 | – | 0.904 | 0.904 |
| tr_Sklar+LadderSelected | 0.928 | 0.889 | – | 0.904 | 0.896 |

**fm_multitarget / mt_rf1: chosen rung and mean absolute score correlation**

| Base | chosen rung | score correlation |
|:--|:-:|:-:|
| KumoTabular | FlowDependence | 0.014 |
| LightGBM | FlowDependence | 0.145 |
| TabFM | None | – |
| TabICL | FlowDependence | 0.021 |
| TabularMLP | ConditionalGaussianCopula | 0.123 |

**fm_multitarget / mt_rf1: joint neural references**

| Row | NLL | ES |
|:--|:-:|:-:|
| torchregress_NSF | -14.809 | 0.154 |
| torchregress_MDN | -13.061 | 0.193 |

**fm_multitarget / mt_scm20d: NLL**

| Row | KumoTabular | LightGBM | TabFM | TabICL | TabularMLP |
|:--|:-:|:-:|:-:|:-:|:-:|
| Indep | – | – | – | – | – |
| GaussCopula | – | – | – | – | – |
| tr_Sklar+Independence | -7.576 | 11.034 | – | -6.067 | 2.557 |
| tr_Sklar+GaussianCopula | -8.437 | 6.112 | – | -7.058 | -0.477 |
| tr_Sklar+MixtureDependence | -7.899 | 7.015 | – | -6.527 | 1.225 |
| tr_Sklar+FlowDependence | -8.100 | 4.365 | – | -6.633 | -0.392 |
| tr_Sklar+LadderSelected | -8.368 | 4.365 | – | -6.995 | -0.392 |

**fm_multitarget / mt_scm20d: ES**

| Row | KumoTabular | LightGBM | TabFM | TabICL | TabularMLP |
|:--|:-:|:-:|:-:|:-:|:-:|
| Indep | 0.623 | 1.341 | 0.698 | 0.657 | 0.934 |
| GaussCopula | 0.622 | 1.278 | 0.696 | 0.655 | 0.924 |
| tr_Sklar+Independence | 0.624 | 1.342 | – | 0.658 | 0.935 |
| tr_Sklar+GaussianCopula | 0.622 | 1.272 | – | 0.656 | 0.924 |
| tr_Sklar+MixtureDependence | 0.623 | 1.140 | – | 0.657 | 0.931 |
| tr_Sklar+FlowDependence | 0.627 | 1.096 | – | 0.664 | 0.933 |
| tr_Sklar+LadderSelected | 0.622 | 1.096 | – | 0.655 | 0.933 |

**fm_multitarget / mt_scm20d: Coverage90_region**

| Row | KumoTabular | LightGBM | TabFM | TabICL | TabularMLP |
|:--|:-:|:-:|:-:|:-:|:-:|
| Indep | 0.891 | 0.914 | 0.891 | 0.890 | 0.890 |
| GaussCopula | 0.886 | 0.898 | 0.890 | 0.889 | 0.906 |
| tr_Sklar+Independence | 0.877 | 0.894 | – | 0.892 | 0.897 |
| tr_Sklar+GaussianCopula | 0.880 | 0.894 | – | 0.863 | 0.897 |
| tr_Sklar+MixtureDependence | 0.889 | 0.890 | – | 0.885 | 0.901 |
| tr_Sklar+FlowDependence | 0.886 | 0.913 | – | 0.894 | 0.894 |
| tr_Sklar+LadderSelected | 0.879 | 0.913 | – | 0.876 | 0.894 |

**fm_multitarget / mt_scm20d: chosen rung and mean absolute score correlation**

| Base | chosen rung | score correlation |
|:--|:-:|:-:|
| KumoTabular | ConditionalGaussianCopula | 0.150 |
| LightGBM | FlowDependence | 0.430 |
| TabFM | None | – |
| TabICL | ConditionalGaussianCopula | 0.181 |
| TabularMLP | FlowDependence | 0.362 |

**fm_multitarget / mt_scm20d: joint neural references**

| Row | NLL | ES |
|:--|:-:|:-:|
| torchregress_NSF | -1.572 | 1.008 |
| torchregress_MDN | 1.787 | 1.502 |

`tr_JointRegressor_full` (all parameters, then the marginal) is skipped by the suite above 16 parameters; `ngboost_MVN` above 16 targets. `mt_rf1` in the `joint_regression` tables is the re-run on library `3c11d77`.

### 4.1 One million rows (`density_parity / synthetic_multitarget_big`, library `d917525`)

| Method | NLL | ES | VS | marginal 90% coverage | fit s |
|:--|:-:|:-:|:-:|:-:|:-:|
| torchregress_JointRegressor | 0.418 | 0.725 | 1.268 | 0.906 | 5717 |
| sbi_NSF | 0.566 | 0.728 | 1.268 | 0.906 | 497 |
| torchregress_NSF | 0.606 | 0.729 | 1.271 | 0.892 | 366 |
| sbi_zuko_NSF | 0.631 | 0.726 | 1.268 | 0.907 | 370 |
| sbi_MAF | 0.696 | 0.729 | 1.272 | 0.909 | 167 |
| torchregress_MDN | 0.720 | 0.729 | 1.277 | 0.902 | 117 |
| sbi_MDN | 0.722 | 0.726 | 1.269 | 0.908 | 143 |
| torchregress_BPF | 0.762 | 0.731 | 1.276 | 0.910 | 727 |
| torchregress_MAF | 0.764 | 0.730 | 1.277 | 0.904 | 164 |
| sbi_zuko_MAF | 0.766 | 0.732 | 1.279 | 0.917 | 178 |
| torchregress_cINN | 0.816 | 0.728 | 1.271 | 0.909 | 184 |
| torchregress_CopulaSpline | 1.321 | 0.730 | 1.273 | 0.901 | 223 |
| torchregress_NFM | 2.449 | 0.796 | 1.435 | 0.975 | 248 |
| torchregress_CFM | – | 0.730 | 1.277 | 0.891 | 67 |

`JointRegressor` split: 940,000 training rows, 20,000 each for validation, recalibration
and conformal calibration, batch 4,096; stacking weights mixture 0.09, Sklar 0.34, flow
0.57. `pzflow_NSF` and `sbi_NPE_NSF` are skipped by the suite at 200,000 rows and above.

### 4.2 Small real sets over three seeds, with the cross-fitted row (library `8d64ef0`)

Run `release_20261126_1811`, seeds 0 to 2. Mean and [minimum, maximum] over the seeds;
the region is each estimator's own 90% region.

**`mt_enb`, 410 training rows, 2 targets**

| Method | NLL | ES | region coverage | median log volume | fit s |
|:--|:-:|:-:|:-:|:-:|:-:|
| tr_JointRegressor_auto | 2.43 [2.22, 2.61] | 1.37 [1.22, 1.47] | 0.90 [0.86, 0.93] | 2.50 [2.24, 2.72] | 13 |
| tr_JointRegressor_cv5 | 2.22 [2.01, 2.32] | 1.34 [1.15, 1.52] | 0.97 [0.96, 0.97] | 2.55 [2.36, 2.69] | 26 |
| tr_JointRegressor_flow | 2.73 [2.23, 3.29] | 1.49 [0.95, 2.08] | 0.89 [0.84, 0.94] | 2.62 [1.74, 3.65] | 2 |
| tr_JointRegressor_sklar | 3.34 [3.22, 3.53] | 1.94 [1.90, 1.96] | 0.93 [0.90, 0.98] | 3.72 [3.17, 4.20] | 2 |
| adapter_DensityEnsemble | 1.91 [1.59, 2.08] | 0.98 [0.89, 1.09] | – | – | 6 |
| adapter_CopulaSpline | 2.81 [2.66, 3.06] | 1.72 [1.52, 1.96] | – | – | 1 |
| torch_MVN_MLP | 3.35 [3.22, 3.47] | 2.00 [1.89, 2.09] | – | – | 0.4 |
| ngboost_MVN | 2.95 [2.88, 2.99] | 1.18 [1.15, 1.23] | – | – | 3 |
| engression | – | 2.11 [2.03, 2.18] | – | – | 0.9 |

**`mt_jura`, 193 training rows, 3 targets**

| Method | NLL | ES | region coverage | median log volume | fit s |
|:--|:-:|:-:|:-:|:-:|:-:|
| tr_JointRegressor_auto | 5.85 [5.69, 6.02] | 3.99 [3.69, 4.15] | 0.85 [0.75, 1.00] | 6.24 [5.31, 7.83] | 5 |
| tr_JointRegressor_cv5 | 5.71 [5.69, 5.76] | 3.79 [3.54, 3.96] | 0.97 [0.96, 0.99] | 6.42 [6.31, 6.50] | 9 |
| tr_JointRegressor_flow | 6.27 [6.14, 6.48] | 4.33 [3.92, 4.60] | 0.87 [0.72, 1.00] | 6.66 [4.97, 8.50] | 0.5 |
| tr_JointRegressor_sklar | 6.34 [6.16, 6.57] | 4.74 [4.10, 5.20] | 0.88 [0.82, 0.97] | 6.59 [5.50, 8.12] | 0.9 |
| adapter_DensityEnsemble | 5.75 [5.58, 5.97] | 3.74 [3.46, 3.98] | – | – | 1 |
| adapter_CopulaSpline | 6.01 [5.88, 6.20] | 3.96 [3.76, 4.17] | – | – | 0.2 |
| torch_MVN_MLP | 7.28 [6.68, 8.30] | 5.08 [4.21, 5.78] | – | – | 0.1 |
| ngboost_MVN | 10.69 [9.36, 11.77] | 4.92 [4.89, 4.95] | – | – | 4 |
| engression | – | 4.56 [4.39, 4.78] | – | – | 0.6 |

The test sets have 154 and 72 rows, so one standard error of a coverage is about 0.024
and 0.035. The cross-conformal region's proven coverage is 1 - 2 alpha (0.80 here) minus
a small term, not 0.90.

### 4.3 Repeated target values in `density_parity` (library `8d64ef0`)

`tools/diagnose_density_ties.py`, seed 0, CANFAR job `d1-ties`: the suite's split, trainer
and 1,000 test rows, four rows per set. A target value that repeats is an atom of the
target distribution, and a continuous density can gain log likelihood on it without
bound, so the raw log score mixes two things: the fit away from the atoms and the height
of the spikes on them. "Jittered" adds Gaussian noise of 0.02 training standard
deviations to the train and test targets (the same noise for every row of the table),
which bounds the density, and refits.

**`california_housing`** (3,500 training rows, 1,984 distinct target values,
4.9% of the rows at the price cap; 43 of the 1,000 test rows are at the cap)

| Method | NLL | NLL at the cap | NLL below the cap | NLL, jittered | ES, jittered |
|:--|:-:|:-:|:-:|:-:|:-:|
| `JointRegressor()` | 0.135 | -1.04 | 0.188 | 0.196 | 0.215 |
| sbi NSF (nflows) | 0.122 | -3.59 | 0.289 | 0.267 | 0.230 |
| sbi NSF (zuko) | 0.184 | -2.46 | 0.303 | 0.296 | 0.233 |
| torchregress NSF (zuko) | 0.262 | -2.10 | 0.368 | 0.297 | 0.234 |

**`mt_rf1`** (7,204 training rows, 8 targets with 230 to 802 distinct values each; the
most frequent value of a target holds 0.9% to 7.6% of the rows; a test row repeats a
training value on 7.9 of its 8 targets on average)

| Method | NLL | ES | NLL, jittered | ES, jittered |
|:--|:-:|:-:|:-:|:-:|
| `JointRegressor()` | -17.75 | 0.089 | -15.04 | 0.089 |
| sbi NSF (nflows) | -17.13 | 0.098 | -12.49 | 0.174 |
| sbi NSF (zuko) | -15.97 | 0.114 | -13.69 | 0.117 |
| torchregress NSF (zuko) | -15.05 | 0.146 | -12.65 | 0.148 |

Reading. On `california_housing` the nflows NSF is ahead only on the capped rows; below
the cap and after jittering, `JointRegressor()` is ahead of the three flows. On `mt_rf1`
every row is made of repeated values; jittering removes about 2.7 nats from
`JointRegressor()` and 4.6 from the nflows NSF, which goes from second to last of the
four. One seed and one noise level: the jittered ranking is evidence about these two
sets, not a general statement about the libraries. The three NSF rows share the encoder
and the trainer, so their differences come from the spline implementations and their
defaults (bin count, tail bound, minimum bin width), which this run does not separate.

### 4.4 Many targets after the sampling changes (library `a5c0d71`)

Run `release_20261126_2058`: the four `joint_regression` jobs with 8, 16 and 32 targets,
every row, seed 0, 1,000 test rows. Profiling the suite had shown that 98% of the
evaluation time of the default at 8 targets was the inverse of the autoregressive flow,
and 97% of the Sklar row's at 32 targets the quantile solver of its mixture marginals;
library `a5c0d71` evaluates each conditioner unit and each target's spline once per
draw, keeps Monte Carlo moments per predictive and solves Gaussian-mixture quantiles in
closed Gaussian form.

**Seconds per job (fit plus evaluation, summed over rows) and per row (evaluation)**

| | `joint_nuisance_d8` | `mt_rf1` (8 targets) | `joint_nuisance_d32` |
|:--|:-:|:-:|:-:|
| library before | `40062c7` | `3c11d77` | `40062c7` |
| job, rows that ran before | 12,455 to 1,319 | 8,024 to 2,606 | 4,906 to 1,443 |
| job, every row | 1,319 | 2,606 | 3,580 (did not finish before) |
| `tr_JointRegressor_auto` | 4,795 to 244 | 2,410 to 266 | 1,614 to 246 |
| `adapter_DensityEnsemble` | 3,744 to 253 | 1,858 to 239 | did not finish to 988 |
| `tr_JointRegressor_flow` | 1,398 to 132 | 758 to 127 | did not finish to 526 |
| `ladder_FlowDependence` | 1,345 to 114 | 678 to 99 | did not finish to 447 |
| `adapter_MixtureMarginals` | 455 to 64 | 265 to 61 | 1,181 to 222 |
| `tr_JointRegressor_sklar` | 12 to 8 | 285 to 72 | 1,258 to 291 |

On `mt_rf1`, where the library was otherwise the same, every log score and energy score
of the re-run equals the earlier one to three decimals. `mt_scm20d` (16 targets) finished
for the first time: 6,120 s over its rows, of which 3,504 s are the fit of `ngboost_MVN`;
the default takes 101 s to fit and 536 s to evaluate.

**`joint_nuisance_d32` with every row: log-score gap to the oracle (nats), energy score, seconds**

| Method | gap | ES | fit s | eval s |
|:--|:-:|:-:|:-:|:-:|
| adapter_DensityEnsemble | 2.77 | 2.591 | 110 | 988 |
| tr_JointRegressor_auto, flow head included (library `6dcd066`) | 3.30 | 2.578 | 155 | 1136 |
| tr_JointRegressor_flow | 4.39 | 2.617 | 28 | 526 |
| adapter_GaussianMarginals | 5.84 | 2.608 | 24 | 4 |
| ladder_GaussianCopula | 7.85 | 2.613 | 24 | 21 |
| ladder_AffineGaussianCopula | 7.96 | 2.616 | 24 | 21 |
| ladder_ConditionalGaussianCopula | 8.12 | 2.615 | 25 | 20 |
| adapter_BinnedMarginals | 8.18 | 2.611 | 24 | 21 |
| ladder_FlowDependence | 8.28 | 2.605 | 39 | 447 |
| adapter_CopulaSpline | 10.21 | 2.736 | 10 | 34 |
| tr_JointRegressor_auto | 10.60 | 2.701 | 51 | 246 |
| adapter_MixtureMarginals | 11.54 | 2.645 | 4 | 222 |
| tr_JointRegressor_sklar | 11.83 | 2.660 | 30 | 291 |
| adapter_SampleMarginals | 12.80 | 2.641 | 24 | 22 |
| torch_MVN_MLP | 13.03 | 3.040 | 6 | 6 |
| recal_Latent | 14.95 | 3.662 | 3 | 4 |
| recal_Scale | 15.13 | 3.657 | 3 | 3 |
| tr_JointRegressor_gaussian | 15.29 | 3.656 | 3 | 4 |
| baseline_UnconditionalGaussian | 19.15 | 5.105 | 0 | 3 |
| recal_Marginal | 20.23 | 3.647 | 3 | 36 |
| tr_JointRegressor_mixture | 24.74 | 2.631 | 3 | 10 |
| ladder_MixtureDependence | 26.89 | 2.649 | 25 | 22 |
| ladder_AffineIndependence | 35.52 | 2.742 | 24 | 21 |
| ladder_Independence | 35.55 | 2.732 | 24 | 21 |
| recal_None | 47.80 | 3.943 | 3 | 3 |
| oracle_truth | 0.00 | 2.561 | – | 4 |
| tr_JointRegressor_energy | – | 2.594 | 3 | 4 |
| engression | – | 2.595 | 13 | 3 |
| ladder_SchaakeShuffle | – | 2.593 | 24 | 7 |

The table of 32 targets in section 4 had no flow rows, and finding 6 read it as "simple
models win". With them, the three-flow ensemble is first and the single flow head second.
The default of `a5c0d71` trains no flow head above 16 targets (a limit set for the cost
of sampling) and is tenth of 24; with the limit at 32 (library `6dcd066`, job `d2-auto32`,
same data and seed) it is second, its stack putting 0.997 of the weight on the flow
copies, with 88.2% coverage of the 90% region (90.2% for the interest pair).

**`mt_scm20d` (16 targets, 4,782 training rows): negative log density, energy score, 90% region, seconds**

| Method | NLL | ES | region coverage | median log volume | fit s | eval s |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| adapter_DensityEnsemble | 86.18 | 252.7 | – | – | 61 | 455 |
| tr_JointRegressor_auto | 86.64 | 275.9 | 0.906 | 91.2 | 101 | 536 |
| tr_JointRegressor_flow | 87.77 | 278.3 | 0.929 | 93.3 | 22 | 251 |
| adapter_CopulaSpline | 89.33 | 355.1 | – | – | 6 | 15 |
| adapter_MixtureMarginals | 90.63 | 239.4 | – | – | 5 | 120 |
| recal_Latent | 90.85 | 413.3 | – | – | 2 | 5 |
| tr_JointRegressor_sklar | 91.37 | 274.4 | 0.922 | 98.3 | 29 | 164 |
| recal_Marginal | 91.73 | 411.8 | – | – | 2 | 18 |
| recal_Scale | 91.83 | 414.4 | – | – | 2 | 4 |
| tr_JointRegressor_gaussian | 91.94 | 415.0 | 0.925 | 95.8 | 2 | 4 |
| torch_MVN_MLP | 92.48 | 401.9 | – | – | 2 | 5 |
| tr_JointRegressor_mixture | 92.99 | 338.2 | 0.881 | 99.4 | 3 | 6 |
| ladder_FlowDependence | 96.22 | 241.6 | – | – | 46 | 200 |
| ngboost_MVN | 96.33 | 516.3 | – | – | 3504 | 20 |
| ladder_AffineGaussianCopula | 97.44 | 255.6 | – | – | 38 | 12 |
| ladder_ConditionalGaussianCopula | 97.47 | 269.8 | – | – | 39 | 12 |
| ladder_MixtureDependence | 99.17 | 251.3 | – | – | 39 | 12 |
| baseline_UnconditionalGaussian | 99.24 | 694.3 | – | – | 0 | 4 |
| ladder_AffineIndependence | 100.72 | 269.4 | – | – | 38 | 12 |
| adapter_SampleMarginals | 101.76 | 234.5 | – | – | 38 | 12 |
| ladder_GaussianCopula | 102.23 | 234.2 | – | – | 38 | 12 |
| adapter_BinnedMarginals | 103.68 | 234.4 | – | – | 38 | 11 |
| ladder_Independence | 104.95 | 234.6 | – | – | 38 | 12 |
| adapter_GaussianMarginals | 108.31 | 242.7 | – | – | 38 | 4 |
| recal_None | 113.14 | 446.5 | – | – | 2 | 4 |
| engression | – | 220.5 | – | – | 16 | 5 |
| ladder_SchaakeShuffle | – | 235.1 | – | – | 38 | 5 |
| tr_JointRegressor_energy | – | 261.7 | 0.915 | 111.9 | 6 | 5 |

The default has the second-best log score (86.64 against 86.18 for the three-flow
ensemble row) and a region that covers 90.6%. Its energy score (275.9) is behind the
quantile-marginal rows (234 to 256) and engression (220.5): on this set the rows built on
pinball-trained marginals draw better than the rows chosen by log score, whatever their
dependence model. The targets are in their own units, so a few large-scale targets weigh
most in that score.

## 5. Reproduce

```bash
FLEX=1 RUN_GROUPS="tabular" JOB_FILTER='^(joint_regression|marginal_ratio|density_parity) ' \
  SEEDS=0 TAB_REPLICAS=7 JOINT_MAX_TEST=1000 scripts/canfar_launch_release.sh launch
RUN_GROUPS="fm" JOB_FILTER='^fm_multitarget ' SEEDS=0 FM_REPLICAS=1 \
  scripts/canfar_launch_release.sh launch
```

The foundation-model group needs its fixed 64 GB (do not pass `FLEX=1`: a flexible session
is capped at 32 GB and died on `mt_scm20d`). For `joint_nuisance_d32` pass `JOINT_METHODS`
without the three pure-flow rows. Result files:
`/arc/projects/astroai/torchregress/harness/runs/<run>/<group>/`.

Section 4.4:

```bash
FLEX=1 RUN_GROUPS="tabular" JOINT_MAX_TEST=1000 SEEDS=0 TAB_REPLICAS=4 \
  JOB_FILTER='^joint_regression (joint_nuisance_d8|joint_nuisance_d32|mt_scm20d|mt_rf1)$' \
  scripts/canfar_launch_release.sh launch
```

Section 4.3 (needs sbi installed in the environment, as the release jobs do):

```bash
PYTHONPATH=src:. python tools/diagnose_density_ties.py california_housing mt_rf1
```

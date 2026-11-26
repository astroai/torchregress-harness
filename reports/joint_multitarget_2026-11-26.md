# Joint multi-target regression: first full-size run of the joint suites (2026-11-26)

Suites `joint_regression`, `marginal_ratio`, `density_parity` and `fm_multitarget`, one
seed (0), on CANFAR. Library `torchregress` at `40062c7`, harness at `0d03862`
(runs `release_20261126_1251` for the tabular group, `release_20261126_1252` for the
foundation-model group). The 1M-row `density_parity` job ran earlier the same day on
library `d917525` (run `release_20261126_1052`), before the changes listed in section 2.

**Read this first.**

- One seed. Differences smaller than the standard errors quoted in the result files
  (`NLLGapSE`, about 0.02 to 0.04 nats on the synthetic designs) are not differences.
- `joint_regression` scores at most 1,000 test rows per job (`JOINT_MAX_TEST=1000`).
- Eleven jobs had not finished when this was written: `joint_regression` on
  `joint_nuisance_d8`, `joint_nuisance_d32`, `mt_rf1`, `mt_scm20d`; `marginal_ratio` on
  `mr_linear_p4`, `mr_linear_p16`; `density_parity` on the four `mt_*` sets;
  `fm_multitarget` on `mt_rf1`. Nothing below speaks for them.
- `tr_JointRegressor_*` rows are the estimator out of the box. It holds out 25% of the
  rows it is given (validation, recalibration, conformal calibration); the hand-written
  rows train on 85% and the suite gives them separate calibration rows.

## 1. Findings

1. **Synthetic designs with known densities (4,000 rows, 3 to 4 targets).** The default
   (`tr_JointRegressor_auto`: three copies of each network head, head types stacked) has
   the smallest log-score gap to the oracle on three of four designs (0.20, 0.34, 0.24
   nats; on the heavy-tailed one the 3-flow `DensityEnsemble` row is 0.02 behind, less
   than one standard error) and is one standard error behind that row on the fourth
   (0.30 against 0.27). Its 90% conformal regions cover 0.89 to 0.92.
2. **Nuisance parameters (50,000 simulations, 2 parameters of interest).** With 62 and 254
   nuisance parameters, and on the nonlinear design with 14, `MarginalRatioEstimator` and
   `JointRegressor` trained on the interest parameters are within 0.01 nats of the exact
   marginal posterior and within 0.005 of the Monte Carlo floor of the energy distance. A
   ratio over all parameters, marginalised afterwards, degrades: effective sample size 187
   to 296 of 16,384 (minimum 1 to 2) and an energy distance 2.4 to 3.1 times the floor.
   sbi's NRE-C on the interest parameters is as accurate on the two linear designs (0.007
   and 0.002) and less so on the nonlinear one (0.023), and trains 6 to 12 times faster
   than `MarginalRatioEstimator`; sbi's NPE has gaps of 0.012 to 0.029.
3. **Against sbi and pzflow on real data (`density_parity`, two sets so far).**
   `JointRegressor()` has the best energy score on both (0.216 and 0.099; next best 0.222
   and 0.143) and the best log score on `energy_efficiency` (-2.83; next pzflow -2.48);
   on `california_housing` sbi's NSF with the shared trainer is ahead on log score (0.12
   against 0.18).
4. **One million rows, 6 targets (library `d917525`).** `JointRegressor()` has the best log
   score (0.418; sbi NSF 0.566, torchregress NSF 0.606) and ties on energy and variogram
   scores, but takes 5,717 s to fit against 370 to 500 s for a single flow. pzflow and
   sbi's own NPE trainer are skipped by the suite at this size.
5. **Foundation-model marginals joined by the dependence ladder (`fm_multitarget`).** On
   `mt_scm20d` (4,800 rows, 16 targets) KumoTabular marginals with the ladder's choice
   reach a joint log density of 8.37 nats per row, against 7.58 for the same marginals
   taken as independent, 1.57 for a conditional spline flow trained from scratch and -1.79
   for a mixture density network (negative log densities -8.37, -7.58, -1.57, +1.79 in
   the tables). On the two small sets (2 and 3 targets, score correlations of 0.06 to
   0.25) the ladder mostly keeps independence and dependence adds nothing measurable.
6. **Small real sets are the weak spot of the default.** On `mt_enb` (410 training rows)
   the default is at 2.22 nats against 1.59 for the 3-flow ensemble row. Reproduced
   locally: the ensemble's members train on 348 rows and average 1.98; the estimator's
   flow copies train on 308 and average 2.49; mixing three members gains about 0.35 in
   both. On `mt_jura` (193 rows) the estimator calibrates regions on 19 rows and the
   realised coverage ranges from 0.71 to 0.99 over seeds (0.72 to 0.89 in this run); with
   the suite's 47 calibration rows it is 0.90 to 0.99. Both come from splitting a small
   sample; cross-fitting (every row trains, regions calibrated out of fold) is the
   proposed fix and is not built.

## 2. What the first run changed in the library

The first full-size run (library `d917525`) exposed four defects or weak defaults. The
tables below are from the run after the first three were fixed.

| Finding in the first run | Change | Effect |
|:--|:--|:--|
| Quantile-grid ladder rows 1.3 to 1.7 nats from the oracle with a standard error of 0.38 on `joint_gauss_xcorr` (a few rows at -100 nats) | Tail scales of `QuantileMarginals`, `SampleMarginals`, `BinnedMarginals` floored relative to a Gaussian-matched tail (`1b50009`) | The same rows are at 0.53 to 0.85 with standard errors of 0.03 to 0.05 |
| A hand-written Gaussian MLP on 85% of the rows ahead of the estimator's Gaussian head (0.33 against 0.41) | Default hold-out 10% / 5% / 10% instead of 15% / 10% / 15% (`1b50009`) | Gaussian head 0.36 against 0.35 for the MLP |
| The 3-flow `DensityEnsemble` row ahead of the default on four of five datasets | `method="auto"` trains three copies of each network head (`40062c7`) | Default 0.28, 0.49, 0.33, 0.38 before; 0.20, 0.34, 0.24, 0.30 after |
| `adapter_SampleMarginals` 1.3 nats above the quantile grid it is drawn from | `SampleMarginals` keeps `round(2 sqrt(S))` knots (`7a39b70`, after this run) | Not in these tables; measured bias per target -0.42 before, -0.08 after at 200 draws |

Tried and not adopted: coupling spline flows (`passes=2`) instead of autoregressive ones,
to make sampling cheaper at many targets. At 8 targets they sample 1.8 to 3.3 times faster
and are 0.35 to 0.45 nats worse; at 3 and 4 targets there is no consistent difference.

## 3. Open problems seen in this run

- **Flow rows at 32 targets do not finish.** The autoregressive flow needs 32 sequential
  passes per layer to sample, and every sampled score needs hundreds of draws per row; one
  such row took more than 15 minutes on 100 test rows. The session running
  `joint_nuisance_d32` died without an error (most likely memory, 32 GB) and was
  resubmitted without the three pure-flow rows.
- **Fit time of the default at scale**: 95 minutes on a million rows with one copy per
  head; three copies are now the default.
- **Small samples**: finding 6.
- **`marginal_ratio` training time**: `MarginalRatioEstimator` takes 340 to 670 s where
  sbi's NRE-C takes 40 to 60 s at the same accuracy on the linear designs.

## 4. Tables

**joint_regression, synthetic designs: test log-score gap to the oracle (nats per row; lower is better)**

| Method | joint_gauss_xcorr | joint_heavy_tail | joint_missing | joint_nongauss |
|:--|:-:|:-:|:-:|:-:|
| tr_JointRegressor_auto | 0.196 | 0.337 | 0.244 | 0.295 |
| tr_JointRegressor_gaussian | 0.362 | 1.407 | 0.348 | 0.739 |
| tr_JointRegressor_mixture | 0.368 | 0.904 | 0.438 | 0.514 |
| tr_JointRegressor_flow | 0.352 | 0.604 | 0.534 | 0.447 |
| tr_JointRegressor_sklar | 0.437 | 0.670 | 0.595 | 0.484 |
| tr_JointRegressor_energy | – | – | – | – |
| adapter_DensityEnsemble | 0.270 | 0.357 | 0.422 | 0.270 |
| adapter_CopulaSpline | 0.324 | 0.624 | 0.344 | 0.656 |
| torch_MVN_MLP | 0.350 | 1.250 | 0.456 | 0.766 |
| ngboost_MVN | 1.103 | 1.889 | 1.230 | 0.889 |
| engression | – | – | – | – |
| baseline_UnconditionalGaussian | 3.168 | 3.132 | 3.157 | 1.685 |

**joint_regression, synthetic designs: energy score (oracle in the first row)**

| Method | joint_gauss_xcorr | joint_heavy_tail | joint_missing | joint_nongauss |
|:--|:-:|:-:|:-:|:-:|
| oracle_truth | 0.398 | 0.799 | 0.387 | 839.757 |
| tr_JointRegressor_auto | 0.410 | 0.820 | 0.405 | 860.191 |
| tr_JointRegressor_gaussian | 0.421 | 0.872 | 0.411 | 874.893 |
| tr_JointRegressor_mixture | 0.422 | 0.850 | 0.414 | 871.978 |
| tr_JointRegressor_flow | 0.421 | 0.840 | 0.414 | 877.215 |
| tr_JointRegressor_sklar | 0.428 | 0.840 | 0.419 | 872.624 |
| tr_JointRegressor_energy | 0.419 | 0.823 | 0.405 | 870.933 |
| adapter_DensityEnsemble | 0.415 | 0.823 | 0.406 | 852.664 |
| adapter_CopulaSpline | 0.421 | 0.838 | 0.407 | 880.783 |
| torch_MVN_MLP | 0.419 | 0.867 | 0.417 | 871.599 |
| ngboost_MVN | 0.519 | 1.043 | 0.515 | 897.726 |
| engression | 0.418 | 0.816 | 0.408 | 858.100 |
| baseline_UnconditionalGaussian | 1.169 | 1.652 | 1.147 | 1180.242 |

**joint_regression, synthetic designs: coverage of the 90% conformal region (default score) and median log volume**

| Method | joint_gauss_xcorr | joint_heavy_tail | joint_missing | joint_nongauss |
|:--|:-:|:-:|:-:|:-:|
| tr_JointRegressor_auto | 0.905 / 0.86 | 0.893 / 3.92 | 0.902 / 0.85 | 0.915 / 23.70 |
| tr_JointRegressor_gaussian | 0.887 / 0.94 | 0.913 / 4.43 | 0.889 / 0.84 | 0.911 / 24.14 |
| tr_JointRegressor_mixture | 0.896 / 0.96 | 0.910 / 4.43 | 0.904 / 1.00 | 0.905 / 23.91 |
| tr_JointRegressor_flow | 0.909 / 1.11 | 0.908 / 4.34 | 0.919 / 1.25 | 0.897 / 23.72 |
| tr_JointRegressor_sklar | 0.904 / 1.10 | 0.875 / 4.08 | 0.898 / 1.18 | 0.913 / 23.88 |
| tr_JointRegressor_energy | 0.896 / 1.24 | 0.904 / 4.26 | 0.902 / 1.23 | 0.918 / 24.43 |

**joint_regression, dependence ladder on quantile-network marginals: log-score gap to the oracle (chosen rung in the last row)**

| Rung | joint_gauss_xcorr | joint_heavy_tail | joint_missing | joint_nongauss |
|:--|:-:|:-:|:-:|:-:|
| ladder_Independence | 0.853 | 0.959 | 0.829 | 0.708 |
| ladder_AffineIndependence | 0.844 | 0.953 | 0.831 | 0.704 |
| ladder_GaussianCopula | 0.773 | 0.775 | 0.737 | 0.705 |
| ladder_AffineGaussianCopula | 0.757 | 0.767 | 0.742 | 0.702 |
| ladder_ConditionalGaussianCopula | 0.527 | 0.768 | 0.622 | 0.698 |
| ladder_MixtureDependence | 0.598 | 0.692 | 0.640 | 0.521 |
| ladder_FlowDependence | 0.576 | 0.688 | 0.669 | 0.464 |
| adapter_MixtureMarginals | 0.540 | 0.722 | 0.693 | 0.620 |
| chosen by the gate | ConditionalGaussianCopula | GaussianCopula | ConditionalGaussianCopula | FlowDependence |

**joint_regression: what the default chose**

| Design | stacking weights | marginal engine | dependence rung | fit s |
|:--|:-:|:-:|:-:|:-:|
| joint_gauss_xcorr | {'gaussian': 0.4348, 'mixture': 0.0867, 'sklar': 0.0001, 'flow': 0.4784} | mixture | conditional_gaussian_copula | 35 |
| joint_heavy_tail | {'gaussian': 0.0, 'mixture': 0.1758, 'sklar': 0.0109, 'flow': 0.8133} | quantile | conditional_mixture | 30 |
| joint_missing | {'gaussian': 0.6901, 'mixture': 0.3099} | None | None | 19 |
| joint_nongauss | {'gaussian': 0.0, 'mixture': 0.1429, 'sklar': 0.0223, 'flow': 0.8348} | mixture | conditional_mixture | 30 |
| mt_enb | {'gaussian': 0.0, 'mixture': 0.0008, 'sklar': 0.0, 'flow': 0.9992} | mixture | independence | 19 |
| mt_jura | {'gaussian': 0.1309, 'mixture': 0.0, 'sklar': 0.0, 'flow': 0.8691} | mixture | independence | 3 |

**joint_regression, real datasets: test negative log density (lower is better)**

| Method | mt_enb | mt_jura |
|:--|:-:|:-:|
| tr_JointRegressor_auto | 2.222 | 6.024 |
| tr_JointRegressor_gaussian | 3.137 | 7.125 |
| tr_JointRegressor_mixture | 3.218 | 6.837 |
| tr_JointRegressor_flow | 2.682 | 6.145 |
| tr_JointRegressor_sklar | 3.529 | 6.281 |
| tr_JointRegressor_energy | – | – |
| adapter_DensityEnsemble | 1.594 | 5.968 |
| adapter_CopulaSpline | 2.661 | 6.199 |
| torch_MVN_MLP | 3.472 | 8.304 |
| ngboost_MVN | 2.985 | 10.937 |
| engression | – | – |
| baseline_UnconditionalGaussian | 5.946 | 8.208 |

**joint_regression, real datasets: energy score**

| Method | mt_enb | mt_jura |
|:--|:-:|:-:|
| tr_JointRegressor_auto | 1.219 | 4.153 |
| tr_JointRegressor_gaussian | 1.821 | 5.478 |
| tr_JointRegressor_mixture | 1.917 | 4.193 |
| tr_JointRegressor_flow | 1.439 | 4.606 |
| tr_JointRegressor_sklar | 1.948 | 4.101 |
| tr_JointRegressor_energy | 2.310 | 4.761 |
| adapter_DensityEnsemble | 0.887 | 3.979 |
| adapter_CopulaSpline | 1.522 | 3.948 |
| torch_MVN_MLP | 2.088 | 5.779 |
| ngboost_MVN | 1.231 | 4.892 |
| engression | 2.031 | 4.777 |
| baseline_UnconditionalGaussian | 8.441 | 9.898 |

**joint_regression, real datasets: coverage of the 90% conformal region / median log volume**

| Method | mt_enb | mt_jura |
|:--|:-:|:-:|
| tr_JointRegressor_auto | 0.929 / 2.72 | 0.806 / 5.57 |
| tr_JointRegressor_gaussian | 0.935 / 2.98 | 0.875 / 6.40 |
| tr_JointRegressor_mixture | 0.909 / 3.17 | 0.861 / 6.16 |
| tr_JointRegressor_flow | 0.883 / 2.48 | 0.722 / 4.98 |
| tr_JointRegressor_sklar | 0.916 / 3.80 | 0.819 / 5.50 |
| tr_JointRegressor_energy | 0.961 / 4.85 | 0.889 / 7.28 |

**marginal_ratio: log-score gap to the exact marginal posterior (nats)**

| Method | mr_linear_p64 | mr_linear_p256 | mr_nonlinear_p16 |
|:--|:-:|:-:|:-:|
| tr_MarginalRatioEstimator | -0.001 | 0.001 | 0.010 |
| tr_JointRatio | – | – | – |
| tr_JointRegressor | 0.002 | 0.004 | 0.008 |
| tr_JointRegressor_full | – | – | – |
| sbi_NPE | 0.012 | 0.018 | 0.029 |
| sbi_NRE_C | 0.007 | 0.002 | 0.023 |

**marginal_ratio: energy distance to exact posterior draws (oracle floor in the first row)**

| Method | mr_linear_p64 | mr_linear_p256 | mr_nonlinear_p16 |
|:--|:-:|:-:|:-:|
| oracle_exact | 0.018 | 0.018 | 0.017 |
| tr_MarginalRatioEstimator | 0.020 | 0.019 | 0.022 |
| tr_JointRatio | 0.051 | 0.044 | 0.052 |
| tr_JointRegressor | 0.018 | 0.019 | 0.020 |
| tr_JointRegressor_full | – | – | 0.023 |
| sbi_NPE | 0.020 | 0.020 | 0.021 |
| sbi_NRE_C | 0.024 | 0.022 | 0.029 |

**marginal_ratio: effective sample size, median / minimum (of 16,384 prior draws), and normalisation (median)**

| Method | mr_linear_p64 | mr_linear_p256 | mr_nonlinear_p16 |
|:--|:-:|:-:|:-:|
| tr_MarginalRatioEstimator | 6744 / 86, Z 1.00 | 7322 / 146, Z 0.99 | 7352 / 6, Z 1.02 |
| tr_JointRatio | 187 / 1, Z 0.90 | 222 / 2, Z 0.97 | 296 / 1, Z 0.97 |
| sbi_NRE_C | 7051 / 252, Z 1.00 | 7506 / 233, Z 1.00 | 7404 / 1, Z 0.99 |

**marginal_ratio: coverage of the 90% conformal region / log volume**

| Method | mr_linear_p64 | mr_linear_p256 | mr_nonlinear_p16 |
|:--|:-:|:-:|:-:|
| oracle_exact | 0.897 / 1.81 | 0.900 / 1.87 | 0.888 / 1.71 |
| tr_MarginalRatioEstimator | 0.893 / 1.82 | 0.901 / 1.88 | 0.892 / 1.69 |
| tr_JointRatio | 0.895 / 2.07 | 0.911 / 2.17 | 0.879 / 1.99 |
| tr_JointRegressor | 0.897 / 1.82 | 0.898 / 1.88 | 0.899 / 1.72 |
| tr_JointRegressor_full | – / – | – / – | 0.870 / 1.98 |
| sbi_NPE | 0.901 / 1.87 | 0.905 / 1.93 | 0.885 / 1.72 |
| sbi_NRE_C | 0.902 / 1.82 | 0.899 / 1.87 | 0.884 / 1.71 |

`tr_JointRegressor_full` (all parameters, then the marginal) is skipped by the suite above 16 parameters.

**marginal_ratio: training time (s)**

| Method | mr_linear_p64 | mr_linear_p256 | mr_nonlinear_p16 |
|:--|:-:|:-:|:-:|
| tr_MarginalRatioEstimator | 342 | 469 | 666 |
| tr_JointRatio | 371 | 771 | 635 |
| tr_JointRegressor | 149 | 167 | 227 |
| tr_JointRegressor_full | – | – | 480 |
| sbi_NPE | 84 | 88 | 98 |
| sbi_NRE_C | 60 | 40 | 59 |



**density_parity: NLL on standardised targets (lower is better)**

| Method | california_housing | energy_efficiency |
|:--|:-:|:-:|
| torchregress_JointRegressor | 0.180 | -2.832 |
| pzflow_NSF | 0.263 | -2.484 |
| sbi_MAF | 0.550 | -1.484 |
| sbi_MDN | 0.287 | -1.286 |
| sbi_NPE_NSF | 0.227 | -1.563 |
| sbi_NSF | 0.122 | -1.171 |
| sbi_zuko_MAF | 0.503 | -1.375 |
| sbi_zuko_NSF | 0.184 | -1.505 |
| torchregress_BPF | 0.291 | -1.575 |
| torchregress_CFM | – | – |
| torchregress_CopulaSpline | 0.254 | -0.993 |
| torchregress_MAF | 0.563 | -1.558 |
| torchregress_MDN | 0.278 | -1.694 |
| torchregress_NFM | 0.599 | 0.526 |
| torchregress_NSF | 0.262 | -1.233 |
| torchregress_cINN | 0.563 | -1.462 |

**density_parity: ES on standardised targets (lower is better)**

| Method | california_housing | energy_efficiency |
|:--|:-:|:-:|
| torchregress_JointRegressor | 0.216 | 0.099 |
| pzflow_NSF | 0.224 | 0.163 |
| sbi_MAF | 0.243 | 0.143 |
| sbi_MDN | 0.231 | 0.223 |
| sbi_NPE_NSF | 0.233 | 0.223 |
| sbi_NSF | 0.222 | 0.247 |
| sbi_zuko_MAF | 0.244 | 0.159 |
| sbi_zuko_NSF | 0.229 | 0.208 |
| torchregress_BPF | 0.229 | 0.151 |
| torchregress_CFM | 0.252 | 0.188 |
| torchregress_CopulaSpline | 0.240 | 0.214 |
| torchregress_MAF | 0.241 | 0.154 |
| torchregress_MDN | 0.229 | 0.188 |
| torchregress_NFM | 0.249 | 0.238 |
| torchregress_NSF | 0.238 | 0.212 |
| torchregress_cINN | 0.241 | 0.160 |

**density_parity: training time (s)**

| Method | california_housing | energy_efficiency |
|:--|:-:|:-:|
| torchregress_JointRegressor | 23 | 16 |
| pzflow_NSF | 18 | 16 |
| sbi_MAF | 4 | 2 |
| sbi_MDN | 4 | 1 |
| sbi_NPE_NSF | 19 | 4 |
| sbi_NSF | 29 | 3 |
| sbi_zuko_MAF | 3 | 2 |
| sbi_zuko_NSF | 12 | 4 |
| torchregress_BPF | 45 | 12 |
| torchregress_CFM | 2 | 1 |
| torchregress_CopulaSpline | 3 | 1 |
| torchregress_MAF | 5 | 2 |
| torchregress_MDN | 4 | 2 |
| torchregress_NFM | 4 | 3 |
| torchregress_NSF | 9 | 3 |
| torchregress_cINN | 5 | 3 |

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

## 5. Reproduce

```bash
FLEX=1 RUN_GROUPS="tabular" JOB_FILTER='^(joint_regression|marginal_ratio|density_parity) ' \
  SEEDS=0 TAB_REPLICAS=7 JOINT_MAX_TEST=1000 scripts/canfar_launch_release.sh launch
RUN_GROUPS="fm" JOB_FILTER='^fm_multitarget ' SEEDS=0 FM_REPLICAS=1 \
  scripts/canfar_launch_release.sh launch
```

The foundation-model group needs its fixed 64 GB (do not pass `FLEX=1`: a flexible session
is capped at 32 GB and died on `mt_scm20d`). Result files:
`/arc/projects/astroai/torchregress/harness/runs/<run>/<group>/`.

# Protocol statistics

Paired tests against the best method of each (dataset, metric), Holm-adjusted, alpha = 0.05; resampled splits use the Nadeau-Bengio correction.  'not worse' counts datasets where a method is best or not significantly worse.

## NLL

10 datasets (joint_gauss_xcorr, joint_heavy_tail, joint_missing, joint_nongauss, joint_nuisance_d32, joint_nuisance_d8, mt_enb, mt_jura, mt_rf1, mt_scm20d), 20 methods; Friedman chi2 = 112.7 (p = 2.5e-15), Iman-Davenport F = 13.12 (p = 1.8e-24), Nemenyi CD = 9.38.
Not on every dataset, so not ranked: ngboost_MVN, tr_JointRegressor_cv5.

| Method | Mean rank | Best on | Not worse on | Wilcoxon-Holm p vs top |
|:--|--:|--:|--:|--:|
| tr_JointRegressor_auto | 1.50 | 5 | 7 / 10 | - |
| adapter_DensityEnsemble | 1.90 | 4 | 6 / 10 | 0.92 |
| tr_JointRegressor_flow | 4.10 | 0 | 2 / 10 | 0.037 |
| adapter_CopulaSpline | 7.00 | 0 | 3 / 10 | 0.037 |
| tr_JointRegressor_sklar | 7.50 | 0 | 2 / 10 | 0.037 |
| tr_JointRegressor_mixture | 7.60 | 0 | 2 / 10 | 0.037 |
| ladder_FlowDependence | 9.30 | 0 | 2 / 10 | 0.037 |
| adapter_MixtureMarginals | 9.50 | 0 | 2 / 10 | 0.037 |
| ladder_AffineGaussianCopula | 10.60 | 0 | 2 / 10 | 0.037 |
| ladder_ConditionalGaussianCopula | 10.60 | 0 | 2 / 10 | 0.037 |
| tr_JointRegressor_gaussian | 11.10 | 0 | 2 / 10 | 0.037 |
| ladder_MixtureDependence | 12.00 | 0 | 2 / 10 | 0.037 |
| torch_MVN_MLP | 12.00 | 0 | 2 / 10 | 0.037 |
| ladder_GaussianCopula | 12.40 | 0 | 2 / 10 | 0.037 |
| adapter_GaussianMarginals | 13.80 | 0 | 2 / 10 | 0.037 |
| ladder_AffineIndependence | 14.50 | 0 | 2 / 10 | 0.037 |
| adapter_BinnedMarginals | 14.90 | 0 | 2 / 10 | 0.037 |
| adapter_SampleMarginals | 16.10 | 0 | 2 / 10 | 0.037 |
| ladder_Independence | 16.10 | 0 | 2 / 10 | 0.037 |
| baseline_UnconditionalGaussian | 17.50 | 0 | 0 / 10 | 0.037 |

### NLL on joint_gauss_xcorr (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 0.8629 | 0.0092 | 0 | - |
| adapter_DensityEnsemble | 10 | 0.9011 | 0.016 | 0.0382 | 0.0014 * |
| torch_MVN_MLP | 10 | 0.9514 | 0.016 | 0.0884 | 7.2e-05 * |
| tr_JointRegressor_gaussian | 10 | 0.9768 | 0.013 | 0.114 | 1.7e-06 * |
| adapter_CopulaSpline | 10 | 1.007 | 0.017 | 0.144 | 1.7e-06 * |
| tr_JointRegressor_flow | 10 | 1.012 | 0.019 | 0.149 | 1.4e-05 * |
| tr_JointRegressor_mixture | 10 | 1.044 | 0.014 | 0.181 | 7.9e-07 * |
| tr_JointRegressor_sklar | 10 | 1.085 | 0.016 | 0.222 | 4.1e-08 * |
| ladder_ConditionalGaussianCopula | 10 | 1.112 | 0.024 | 0.249 | 1.7e-06 * |
| ladder_FlowDependence | 10 | 1.123 | 0.022 | 0.26 | 7.9e-07 * |
| ladder_MixtureDependence | 10 | 1.143 | 0.026 | 0.28 | 1.7e-06 * |
| adapter_GaussianMarginals | 10 | 1.165 | 0.023 | 0.302 | 1.7e-07 * |
| adapter_MixtureMarginals | 10 | 1.181 | 0.016 | 0.318 | 8.4e-10 * |
| ladder_GaussianCopula | 10 | 1.299 | 0.03 | 0.436 | 2e-07 * |
| ladder_AffineGaussianCopula | 10 | 1.299 | 0.027 | 0.436 | 1e-07 * |
| adapter_BinnedMarginals | 10 | 1.311 | 0.031 | 0.448 | 2.6e-07 * |
| ladder_Independence | 10 | 1.377 | 0.03 | 0.514 | 7.3e-08 * |
| ladder_AffineIndependence | 10 | 1.378 | 0.028 | 0.515 | 4.1e-08 * |
| adapter_SampleMarginals | 10 | 1.578 | 0.027 | 0.715 | 1.2e-09 * |
| ngboost_MVN | 10 | 1.745 | 0.015 | 0.882 | 3e-14 * |
| baseline_UnconditionalGaussian | 10 | 3.841 | 0.01 | 2.98 | 4.5e-19 * |

### NLL on joint_heavy_tail (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 3.317 | 0.03 | 0 | - |
| adapter_DensityEnsemble | 10 | 3.348 | 0.025 | 0.0311 | 0.025 * |
| tr_JointRegressor_flow | 10 | 3.53 | 0.028 | 0.213 | 1.1e-06 * |
| ladder_FlowDependence | 10 | 3.539 | 0.036 | 0.222 | 3.9e-06 * |
| ladder_MixtureDependence | 10 | 3.565 | 0.041 | 0.248 | 2.1e-06 * |
| ladder_AffineGaussianCopula | 10 | 3.649 | 0.037 | 0.332 | 9.8e-08 * |
| ladder_ConditionalGaussianCopula | 10 | 3.655 | 0.037 | 0.338 | 9.7e-08 * |
| adapter_CopulaSpline | 10 | 3.657 | 0.038 | 0.34 | 9.5e-08 * |
| tr_JointRegressor_sklar | 10 | 3.658 | 0.042 | 0.341 | 2.2e-06 * |
| ladder_GaussianCopula | 10 | 3.664 | 0.041 | 0.347 | 2.3e-07 * |
| adapter_MixtureMarginals | 10 | 3.673 | 0.042 | 0.356 | 1.8e-07 * |
| tr_JointRegressor_mixture | 10 | 3.69 | 0.043 | 0.373 | 7.1e-07 * |
| adapter_BinnedMarginals | 10 | 3.768 | 0.046 | 0.451 | 1.3e-07 * |
| ladder_AffineIndependence | 10 | 3.865 | 0.04 | 0.548 | 5.8e-09 * |
| ladder_Independence | 10 | 3.881 | 0.045 | 0.564 | 3.9e-08 * |
| adapter_SampleMarginals | 10 | 4.015 | 0.045 | 0.698 | 1e-08 * |
| tr_JointRegressor_gaussian | 10 | 4.409 | 0.096 | 1.09 | 2e-06 * |
| torch_MVN_MLP | 10 | 4.465 | 0.11 | 1.15 | 6.9e-06 * |
| adapter_GaussianMarginals | 10 | 4.774 | 0.071 | 1.46 | 6.8e-09 * |
| ngboost_MVN | 10 | 5.001 | 0.068 | 1.68 | 4.8e-09 * |
| baseline_UnconditionalGaussian | 10 | 6.173 | 0.032 | 2.86 | 1.5e-13 * |

### NLL on joint_missing (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 0.9341 | 0.017 | 0 | - |
| tr_JointRegressor_gaussian | 10 | 1.055 | 0.023 | 0.121 | 8.9e-06 * |
| adapter_CopulaSpline | 10 | 1.061 | 0.023 | 0.127 | 8.9e-06 * |
| adapter_DensityEnsemble | 10 | 1.084 | 0.023 | 0.15 | 8.9e-06 * |
| tr_JointRegressor_mixture | 10 | 1.146 | 0.019 | 0.212 | 3.7e-08 * |
| tr_JointRegressor_sklar | 10 | 1.232 | 0.017 | 0.298 | 7.1e-07 * |
| tr_JointRegressor_flow | 10 | 1.233 | 0.017 | 0.299 | 2.5e-08 * |
| torch_MVN_MLP | 10 | 1.255 | 0.037 | 0.321 | 1.9e-06 * |
| ladder_ConditionalGaussianCopula | 10 | 1.374 | 0.025 | 0.44 | 2.3e-08 * |
| ladder_FlowDependence | 10 | 1.406 | 0.028 | 0.471 | 3.7e-08 * |
| ladder_MixtureDependence | 10 | 1.412 | 0.027 | 0.478 | 2.2e-08 * |
| adapter_GaussianMarginals | 10 | 1.414 | 0.037 | 0.48 | 4.6e-07 * |
| adapter_MixtureMarginals | 10 | 1.428 | 0.019 | 0.493 | 3.1e-09 * |
| ladder_AffineGaussianCopula | 10 | 1.513 | 0.027 | 0.579 | 1.1e-08 * |
| ladder_GaussianCopula | 10 | 1.53 | 0.031 | 0.596 | 2.3e-08 * |
| adapter_BinnedMarginals | 10 | 1.549 | 0.033 | 0.614 | 2.3e-08 * |
| ladder_AffineIndependence | 10 | 1.572 | 0.026 | 0.638 | 6.3e-09 * |
| ladder_Independence | 10 | 1.589 | 0.03 | 0.655 | 1.3e-08 * |
| adapter_SampleMarginals | 10 | 1.784 | 0.034 | 0.85 | 6.1e-09 * |
| ngboost_MVN | 10 | 1.913 | 0.023 | 0.979 | 3.5e-12 * |
| baseline_UnconditionalGaussian | 10 | 3.841 | 0.014 | 2.91 | 1.2e-17 * |

### NLL on joint_nongauss (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **adapter_DensityEnsemble** | 10 | 23.56 | 0.011 | 0 | - |
| tr_JointRegressor_auto | 10 | 23.58 | 0.015 | 0.0193 | 0.021 * |
| tr_JointRegressor_flow | 10 | 23.7 | 0.022 | 0.144 | 2.8e-06 * |
| ladder_FlowDependence | 10 | 23.73 | 0.025 | 0.175 | 5.1e-06 * |
| tr_JointRegressor_sklar | 10 | 23.77 | 0.012 | 0.209 | 4.7e-10 * |
| tr_JointRegressor_mixture | 10 | 23.77 | 0.015 | 0.209 | 7.7e-09 * |
| ladder_MixtureDependence | 10 | 23.77 | 0.022 | 0.213 | 3.2e-07 * |
| adapter_MixtureMarginals | 10 | 23.9 | 0.02 | 0.341 | 1.6e-09 * |
| adapter_CopulaSpline | 10 | 23.93 | 0.019 | 0.369 | 1e-09 * |
| ladder_ConditionalGaussianCopula | 10 | 23.97 | 0.02 | 0.407 | 1.6e-09 * |
| ladder_AffineGaussianCopula | 10 | 23.97 | 0.02 | 0.407 | 1.4e-09 * |
| ladder_GaussianCopula | 10 | 23.97 | 0.021 | 0.408 | 1.6e-09 * |
| ladder_AffineIndependence | 10 | 23.97 | 0.02 | 0.408 | 1.4e-09 * |
| ladder_Independence | 10 | 23.97 | 0.021 | 0.409 | 1.6e-09 * |
| adapter_BinnedMarginals | 10 | 23.99 | 0.025 | 0.426 | 5.6e-09 * |
| tr_JointRegressor_gaussian | 10 | 24.05 | 0.025 | 0.492 | 2.4e-09 * |
| torch_MVN_MLP | 10 | 24.05 | 0.024 | 0.494 | 1.3e-09 * |
| adapter_GaussianMarginals | 10 | 24.11 | 0.028 | 0.554 | 2.4e-09 * |
| ngboost_MVN | 10 | 24.2 | 0.028 | 0.636 | 1.6e-09 * |
| adapter_SampleMarginals | 10 | 24.24 | 0.024 | 0.683 | 1.5e-10 * |
| baseline_UnconditionalGaussian | 10 | 25.03 | 0.014 | 1.47 | 2e-15 * |

### NLL on joint_nuisance_d32 (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **adapter_DensityEnsemble** | 10 | -6.565 | 0.086 | 0 | - |
| tr_JointRegressor_auto | 10 | -6.283 | 0.1 | 0.282 | 0.001 * |
| tr_JointRegressor_flow | 10 | -5.159 | 0.084 | 1.41 | 6.5e-09 * |
| adapter_GaussianMarginals | 10 | -3.422 | 0.14 | 3.14 | 1.2e-10 * |
| ladder_GaussianCopula | 10 | -1.234 | 0.16 | 5.33 | 9.1e-12 * |
| ladder_AffineGaussianCopula | 10 | -1.166 | 0.15 | 5.4 | 8.8e-12 * |
| ladder_ConditionalGaussianCopula | 10 | -1.151 | 0.15 | 5.41 | 5.6e-12 * |
| ladder_FlowDependence | 10 | -1.012 | 0.2 | 5.55 | 1.2e-10 * |
| adapter_BinnedMarginals | 10 | -0.8247 | 0.18 | 5.74 | 1.6e-11 * |
| adapter_CopulaSpline | 10 | 0.68 | 0.1 | 7.25 | 8.8e-14 * |
| tr_JointRegressor_sklar | 10 | 1.522 | 0.56 | 8.09 | 5.6e-07 * |
| adapter_MixtureMarginals | 10 | 1.957 | 0.12 | 8.52 | 7e-13 * |
| torch_MVN_MLP | 10 | 3.703 | 0.21 | 10.3 | 8.8e-12 * |
| adapter_SampleMarginals | 10 | 3.994 | 0.17 | 10.6 | 1.8e-13 * |
| tr_JointRegressor_gaussian | 10 | 5.723 | 0.11 | 12.3 | 2.2e-14 * |
| baseline_UnconditionalGaussian | 10 | 9.605 | 0.072 | 16.2 | 6.4e-19 * |
| tr_JointRegressor_mixture | 10 | 16.05 | 0.15 | 22.6 | 3.7e-16 * |
| ladder_MixtureDependence | 10 | 18.41 | 0.19 | 25 | 3.7e-16 * |
| ladder_AffineIndependence | 10 | 26.98 | 0.16 | 33.5 | 9.4e-18 * |
| ladder_Independence | 10 | 27 | 0.16 | 33.6 | 7.3e-18 * |

### NLL on joint_nuisance_d8 (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 1.284 | 0.035 | 0 | - |
| adapter_DensityEnsemble | 10 | 1.417 | 0.031 | 0.133 | 3e-06 * |
| tr_JointRegressor_flow | 10 | 1.873 | 0.035 | 0.589 | 2.6e-07 * |
| tr_JointRegressor_mixture | 10 | 1.92 | 0.062 | 0.636 | 1.5e-06 * |
| torch_MVN_MLP | 10 | 1.983 | 0.053 | 0.699 | 2.4e-08 * |
| adapter_CopulaSpline | 10 | 2.045 | 0.038 | 0.761 | 2.6e-10 * |
| tr_JointRegressor_gaussian | 10 | 2.062 | 0.054 | 0.778 | 4.2e-08 * |
| adapter_GaussianMarginals | 10 | 2.562 | 0.075 | 1.28 | 2.4e-08 * |
| ladder_ConditionalGaussianCopula | 10 | 2.96 | 0.063 | 1.68 | 1.8e-10 * |
| ladder_FlowDependence | 10 | 2.963 | 0.05 | 1.68 | 3.5e-11 * |
| ladder_MixtureDependence | 10 | 3.031 | 0.059 | 1.75 | 1.5e-10 * |
| ladder_GaussianCopula | 10 | 3.084 | 0.066 | 1.8 | 1.5e-10 * |
| ladder_AffineGaussianCopula | 10 | 3.122 | 0.061 | 1.84 | 9e-11 * |
| adapter_BinnedMarginals | 10 | 3.167 | 0.07 | 1.88 | 1.8e-10 * |
| tr_JointRegressor_sklar | 10 | 3.506 | 0.14 | 2.22 | 1.3e-07 * |
| adapter_MixtureMarginals | 10 | 3.54 | 0.043 | 2.26 | 5.8e-12 * |
| adapter_SampleMarginals | 10 | 4.228 | 0.072 | 2.94 | 2.9e-12 * |
| ngboost_MVN | 10 | 7.252 | 0.014 | 5.97 | 1.8e-16 * |
| ladder_AffineIndependence | 10 | 8.585 | 0.051 | 7.3 | 3.5e-17 * |
| ladder_Independence | 10 | 8.588 | 0.053 | 7.3 | 6.6e-17 * |
| baseline_UnconditionalGaussian | 10 | 10.72 | 0.014 | 9.43 | 4e-18 * |

### NLL on mt_enb (resampled splits, n_test/n_train = 0.38)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **adapter_DensityEnsemble** | 10 | 1.64 | 0.051 | 0 | - |
| tr_JointRegressor_cv5 | 10 | 1.826 | 0.061 | 0.186 | 0.11 |
| tr_JointRegressor_auto | 10 | 1.838 | 0.066 | 0.198 | 0.12 |
| adapter_CopulaSpline | 10 | 2.041 | 0.086 | 0.401 | 0.11 |
| tr_JointRegressor_flow | 10 | 2.201 | 0.082 | 0.561 | 0.017 * |
| adapter_MixtureMarginals | 10 | 2.406 | 0.095 | 0.766 | 0.006 * |
| tr_JointRegressor_mixture | 10 | 2.672 | 0.11 | 1.03 | 0.0062 * |
| tr_JointRegressor_sklar | 10 | 2.791 | 0.12 | 1.15 | 0.0062 * |
| ngboost_MVN | 10 | 2.964 | 0.063 | 1.32 | 3e-05 * |
| adapter_GaussianMarginals | 10 | 3.131 | 0.14 | 1.49 | 0.006 * |
| ladder_AffineIndependence | 10 | 3.258 | 0.1 | 1.62 | 0.002 * |
| torch_MVN_MLP | 10 | 3.264 | 0.14 | 1.62 | 0.00051 * |
| ladder_AffineGaussianCopula | 10 | 3.27 | 0.11 | 1.63 | 0.0024 * |
| ladder_FlowDependence | 10 | 3.285 | 0.17 | 1.64 | 0.006 * |
| ladder_ConditionalGaussianCopula | 10 | 3.293 | 0.13 | 1.65 | 0.0033 * |
| ladder_Independence | 10 | 3.305 | 0.087 | 1.67 | 0.00061 * |
| ladder_GaussianCopula | 10 | 3.323 | 0.091 | 1.68 | 0.00059 * |
| adapter_BinnedMarginals | 10 | 3.361 | 0.092 | 1.72 | 0.00051 * |
| adapter_SampleMarginals | 10 | 3.379 | 0.094 | 1.74 | 0.00075 * |
| tr_JointRegressor_gaussian | 10 | 3.468 | 0.11 | 1.83 | 3.7e-05 * |
| ladder_MixtureDependence | 10 | 3.478 | 0.26 | 1.84 | 0.038 * |
| baseline_UnconditionalGaussian | 10 | 5.896 | 0.026 | 4.26 | 8.4e-11 * |

### NLL on mt_jura (resampled splits, n_test/n_train = 0.37)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_cv5** | 10 | 5.88 | 0.058 | 0 | - |
| adapter_DensityEnsemble | 10 | 6.032 | 0.085 | 0.152 | 0.49 |
| tr_JointRegressor_auto | 10 | 6.093 | 0.14 | 0.213 | 0.69 |
| adapter_CopulaSpline | 10 | 6.38 | 0.097 | 0.5 | 0.43 |
| tr_JointRegressor_flow | 10 | 6.478 | 0.15 | 0.599 | 0.43 |
| adapter_MixtureMarginals | 10 | 6.512 | 0.13 | 0.632 | 0.36 |
| tr_JointRegressor_sklar | 10 | 6.583 | 0.14 | 0.703 | 0.29 |
| tr_JointRegressor_mixture | 10 | 6.74 | 0.13 | 0.86 | 0.087 |
| ladder_AffineGaussianCopula | 10 | 6.763 | 0.16 | 0.883 | 0.46 |
| ladder_AffineIndependence | 10 | 6.77 | 0.16 | 0.89 | 0.46 |
| ladder_MixtureDependence | 10 | 6.777 | 0.15 | 0.897 | 0.42 |
| ladder_FlowDependence | 10 | 6.786 | 0.2 | 0.906 | 0.46 |
| ladder_ConditionalGaussianCopula | 10 | 6.857 | 0.19 | 0.977 | 0.46 |
| ladder_Independence | 10 | 6.969 | 0.2 | 1.09 | 0.46 |
| ladder_GaussianCopula | 10 | 6.997 | 0.21 | 1.12 | 0.46 |
| adapter_SampleMarginals | 10 | 7.242 | 0.25 | 1.36 | 0.46 |
| adapter_BinnedMarginals | 10 | 7.25 | 0.24 | 1.37 | 0.43 |
| tr_JointRegressor_gaussian | 10 | 7.435 | 0.22 | 1.56 | 0.16 |
| torch_MVN_MLP | 10 | 7.941 | 0.44 | 2.06 | 0.46 |
| baseline_UnconditionalGaussian | 10 | 8.527 | 0.11 | 2.65 | 3.9e-06 * |
| adapter_GaussianMarginals | 10 | 10.1 | 2.3 | 4.22 | 0.69 |
| ngboost_MVN | 10 | 15.83 | 1.2 | 9.95 | 0.091 |

### NLL on mt_rf1 (resampled splits, n_test/n_train = 0.21)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 8.514 | 1.5 | 0 | - |
| tr_JointRegressor_sklar | 10 | 10.43 | 1.5 | 1.92 | 1 |
| tr_JointRegressor_mixture | 10 | 10.65 | 0.85 | 2.13 | 1 |
| adapter_DensityEnsemble | 10 | 10.84 | 1.3 | 2.33 | 0.5 |
| tr_JointRegressor_flow | 10 | 10.86 | 1.5 | 2.35 | 0.11 |
| baseline_UnconditionalGaussian | 10 | 31.17 | 2.5 | 22.7 | 2e-05 * |
| ngboost_MVN | 10 | 36.98 | 16 | 28.5 | 1 |
| adapter_MixtureMarginals | 10 | 90.82 | 41 | 82.3 | 1 |
| tr_JointRegressor_gaussian | 10 | 878.1 | 8.6e+02 | 870 | 1 |
| adapter_SampleMarginals | 10 | 1506 | 2.3e+02 | 1.5e+03 | 0.093 |
| ladder_GaussianCopula | 10 | 1715 | 2.8e+02 | 1.71e+03 | 0.11 |
| ladder_AffineGaussianCopula | 10 | 1715 | 2.8e+02 | 1.71e+03 | 0.11 |
| ladder_Independence | 10 | 1715 | 2.8e+02 | 1.71e+03 | 0.11 |
| ladder_AffineIndependence | 10 | 1715 | 2.8e+02 | 1.71e+03 | 0.11 |
| ladder_FlowDependence | 10 | 1717 | 2.8e+02 | 1.71e+03 | 0.11 |
| ladder_MixtureDependence | 10 | 1747 | 2.9e+02 | 1.74e+03 | 0.11 |
| adapter_BinnedMarginals | 10 | 1760 | 2.8e+02 | 1.75e+03 | 0.11 |
| adapter_GaussianMarginals | 10 | 1.343e+07 | 2.1e+06 | 1.34e+07 | 0.092 |
| ladder_ConditionalGaussianCopula | 10 | 3.626e+14 | 3.6e+14 | 3.63e+14 | 1 |
| adapter_CopulaSpline | 7 | 8.717e+27 | 5.8e+27 | 8.72e+27 | 1 |
| torch_MVN_MLP | 6 | 7.323e+33 | 6.8e+33 | 7.32e+33 | 1 |

### NLL on mt_scm20d (resampled splits, n_test/n_train = 0.21)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **adapter_DensityEnsemble** | 10 | 86.85 | 0.072 | 0 | - |
| tr_JointRegressor_auto | 10 | 87.06 | 0.11 | 0.21 | 0.036 * |
| tr_JointRegressor_flow | 10 | 88.63 | 0.11 | 1.78 | 9.2e-07 * |
| adapter_CopulaSpline | 10 | 90.33 | 0.089 | 3.48 | 1.5e-10 * |
| adapter_MixtureMarginals | 10 | 91.06 | 0.15 | 4.21 | 2.2e-07 * |
| tr_JointRegressor_sklar | 10 | 91.66 | 0.11 | 4.82 | 2.7e-10 * |
| tr_JointRegressor_gaussian | 10 | 93.04 | 0.16 | 6.19 | 2.9e-09 * |
| torch_MVN_MLP | 10 | 93.81 | 0.21 | 6.96 | 2e-08 * |
| tr_JointRegressor_mixture | 10 | 93.86 | 0.17 | 7.01 | 2.2e-09 * |
| ladder_FlowDependence | 10 | 95.88 | 0.7 | 9.04 | 0.00013 * |
| ngboost_MVN | 10 | 96.96 | 0.15 | 10.1 | 1.2e-11 * |
| ladder_AffineGaussianCopula | 10 | 96.99 | 0.67 | 10.1 | 5.9e-05 * |
| ladder_ConditionalGaussianCopula | 10 | 97.05 | 0.69 | 10.2 | 6.1e-05 * |
| ladder_MixtureDependence | 10 | 98.38 | 0.64 | 11.5 | 2e-05 * |
| baseline_UnconditionalGaussian | 10 | 99.63 | 0.14 | 12.8 | 1.3e-12 * |
| ladder_AffineIndependence | 10 | 99.99 | 0.64 | 13.1 | 7.3e-06 * |
| adapter_SampleMarginals | 10 | 101.1 | 0.92 | 14.2 | 5.9e-05 * |
| ladder_GaussianCopula | 10 | 101.4 | 1.1 | 14.6 | 0.00013 * |
| adapter_BinnedMarginals | 10 | 102.9 | 1.2 | 16 | 0.00013 * |
| ladder_Independence | 10 | 103.8 | 1.1 | 16.9 | 5.6e-05 * |
| adapter_GaussianMarginals | 10 | 109.8 | 2.2 | 22.9 | 0.0004 * |

## ES

10 datasets (joint_gauss_xcorr, joint_heavy_tail, joint_missing, joint_nongauss, joint_nuisance_d32, joint_nuisance_d8, mt_enb, mt_jura, mt_rf1, mt_scm20d), 23 methods; Friedman chi2 = 102.8 (p = 2.1e-12), Iman-Davenport F = 7.895 (p = 2e-17), Nemenyi CD = 11.
Not on every dataset, so not ranked: ngboost_MVN, tr_JointRegressor_cv5.

| Method | Mean rank | Best on | Not worse on | Wilcoxon-Holm p vs top |
|:--|--:|--:|--:|--:|
| adapter_DensityEnsemble | 2.90 | 3 | 7 / 10 | - |
| tr_JointRegressor_auto | 3.10 | 4 | 8 / 10 | 0.84 |
| engression | 6.80 | 2 | 3 / 10 | 0.84 |
| adapter_BinnedMarginals | 7.60 | 0 | 2 / 10 | 0.84 |
| tr_JointRegressor_energy | 8.30 | 0 | 3 / 10 | 0.84 |
| ladder_SchaakeShuffle | 8.60 | 0 | 2 / 10 | 0.84 |
| ladder_GaussianCopula | 8.80 | 0 | 2 / 10 | 0.84 |
| adapter_GaussianMarginals | 9.70 | 0 | 2 / 10 | 0.84 |
| tr_JointRegressor_flow | 11.00 | 0 | 3 / 10 | 0.043 |
| adapter_CopulaSpline | 12.20 | 0 | 3 / 10 | 0.043 |
| ladder_FlowDependence | 12.50 | 0 | 2 / 10 | 0.84 |
| ladder_Independence | 12.90 | 0 | 2 / 10 | 0.84 |
| ladder_MixtureDependence | 13.10 | 0 | 2 / 10 | 0.84 |
| ladder_ConditionalGaussianCopula | 13.20 | 0 | 2 / 10 | 0.043 |
| ladder_AffineGaussianCopula | 13.60 | 0 | 2 / 10 | 0.84 |
| adapter_MixtureMarginals | 14.00 | 0 | 3 / 10 | 0.84 |
| adapter_SampleMarginals | 14.40 | 0 | 2 / 10 | 0.84 |
| tr_JointRegressor_mixture | 14.60 | 0 | 3 / 10 | 0.043 |
| tr_JointRegressor_sklar | 16.00 | 0 | 3 / 10 | 0.043 |
| torch_MVN_MLP | 16.20 | 0 | 4 / 10 | 0.055 |
| tr_JointRegressor_gaussian | 16.50 | 0 | 2 / 10 | 0.043 |
| ladder_AffineIndependence | 17.00 | 0 | 2 / 10 | 0.043 |
| baseline_UnconditionalGaussian | 23.00 | 0 | 0 / 10 | 0.043 |

### ES on joint_gauss_xcorr (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 0.4016 | 0.0021 | 0 | - |
| adapter_DensityEnsemble | 10 | 0.4021 | 0.0026 | 0.000487 | 0.58 |
| engression | 10 | 0.4049 | 0.0029 | 0.00328 | 0.028 * |
| torch_MVN_MLP | 10 | 0.4062 | 0.0025 | 0.0046 | 0.00021 * |
| tr_JointRegressor_gaussian | 10 | 0.4074 | 0.0023 | 0.00579 | 3.8e-05 * |
| tr_JointRegressor_energy | 10 | 0.4088 | 0.0026 | 0.00721 | 2.1e-05 * |
| ladder_ConditionalGaussianCopula | 10 | 0.4103 | 0.0026 | 0.00874 | 3.9e-06 * |
| adapter_CopulaSpline | 10 | 0.4106 | 0.0024 | 0.00902 | 2.4e-06 * |
| adapter_GaussianMarginals | 10 | 0.411 | 0.0027 | 0.00948 | 3.9e-06 * |
| adapter_BinnedMarginals | 10 | 0.4112 | 0.0026 | 0.00966 | 2.3e-06 * |
| ladder_MixtureDependence | 10 | 0.4113 | 0.0028 | 0.00971 | 1.3e-05 * |
| ladder_SchaakeShuffle | 10 | 0.4115 | 0.0027 | 0.00993 | 3.9e-06 * |
| ladder_GaussianCopula | 10 | 0.4115 | 0.0026 | 0.00996 | 1.6e-06 * |
| ladder_FlowDependence | 10 | 0.4116 | 0.0028 | 0.00999 | 1.6e-05 * |
| tr_JointRegressor_flow | 10 | 0.4117 | 0.0026 | 0.0102 | 0.00021 * |
| adapter_MixtureMarginals | 10 | 0.4125 | 0.002 | 0.0109 | 2.9e-08 * |
| ladder_Independence | 10 | 0.4126 | 0.0026 | 0.011 | 6.8e-07 * |
| ladder_AffineGaussianCopula | 10 | 0.4132 | 0.0027 | 0.0117 | 1.5e-06 * |
| tr_JointRegressor_mixture | 10 | 0.4137 | 0.002 | 0.0121 | 6.2e-07 * |
| adapter_SampleMarginals | 10 | 0.4143 | 0.0026 | 0.0127 | 1.7e-07 * |
| ladder_AffineIndependence | 10 | 0.4144 | 0.0027 | 0.0128 | 7.1e-07 * |
| tr_JointRegressor_sklar | 10 | 0.4155 | 0.0025 | 0.0139 | 1.5e-06 * |
| ngboost_MVN | 10 | 0.5122 | 0.0024 | 0.111 | 1.6e-12 * |
| baseline_UnconditionalGaussian | 10 | 1.16 | 0.0038 | 0.758 | 6.2e-17 * |

### ES on joint_heavy_tail (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **engression** | 10 | 0.8312 | 0.0081 | 0 | - |
| tr_JointRegressor_auto | 10 | 0.8325 | 0.0083 | 0.0013 | 0.33 |
| adapter_DensityEnsemble | 10 | 0.8334 | 0.0077 | 0.00214 | 0.33 |
| tr_JointRegressor_energy | 10 | 0.8404 | 0.0091 | 0.00919 | 0.00061 * |
| ladder_SchaakeShuffle | 10 | 0.8406 | 0.0084 | 0.00939 | 0.0001 * |
| adapter_BinnedMarginals | 10 | 0.8417 | 0.0085 | 0.0105 | 8e-05 * |
| adapter_GaussianMarginals | 10 | 0.8422 | 0.0088 | 0.011 | 0.0001 * |
| ladder_GaussianCopula | 10 | 0.8423 | 0.0085 | 0.011 | 5.7e-05 * |
| ladder_FlowDependence | 10 | 0.8446 | 0.0084 | 0.0134 | 0.0001 * |
| ladder_MixtureDependence | 10 | 0.8449 | 0.008 | 0.0137 | 4.8e-05 * |
| ladder_Independence | 10 | 0.8457 | 0.0085 | 0.0145 | 1.1e-05 * |
| adapter_SampleMarginals | 10 | 0.8486 | 0.008 | 0.0173 | 7.8e-06 * |
| ladder_AffineGaussianCopula | 10 | 0.8487 | 0.0081 | 0.0175 | 2e-05 * |
| ladder_ConditionalGaussianCopula | 10 | 0.8491 | 0.0082 | 0.0179 | 3.1e-05 * |
| adapter_MixtureMarginals | 10 | 0.8502 | 0.0088 | 0.019 | 1.4e-05 * |
| tr_JointRegressor_flow | 10 | 0.8509 | 0.0075 | 0.0196 | 0.0001 * |
| ladder_AffineIndependence | 10 | 0.8529 | 0.0082 | 0.0217 | 5.2e-06 * |
| adapter_CopulaSpline | 10 | 0.8531 | 0.0092 | 0.0219 | 1.4e-05 * |
| tr_JointRegressor_sklar | 10 | 0.855 | 0.0085 | 0.0238 | 8.6e-05 * |
| tr_JointRegressor_mixture | 10 | 0.8642 | 0.008 | 0.0329 | 3.7e-07 * |
| tr_JointRegressor_gaussian | 10 | 0.9038 | 0.025 | 0.0725 | 0.036 * |
| torch_MVN_MLP | 10 | 0.9208 | 0.036 | 0.0896 | 0.067 |
| ngboost_MVN | 10 | 1.037 | 0.0079 | 0.206 | 5.3e-10 * |
| baseline_UnconditionalGaussian | 10 | 1.664 | 0.0087 | 0.833 | 3.9e-15 * |

### ES on joint_missing (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 0.4067 | 0.0023 | 0 | - |
| adapter_DensityEnsemble | 10 | 0.4103 | 0.0024 | 0.00358 | 0.0022 * |
| engression | 10 | 0.4116 | 0.0022 | 0.0049 | 0.0015 * |
| tr_JointRegressor_energy | 10 | 0.4118 | 0.0023 | 0.00509 | 0.00068 * |
| tr_JointRegressor_gaussian | 10 | 0.412 | 0.0022 | 0.00535 | 0.00078 * |
| adapter_CopulaSpline | 10 | 0.4142 | 0.0028 | 0.00752 | 0.0014 * |
| tr_JointRegressor_mixture | 10 | 0.418 | 0.0022 | 0.0113 | 8.8e-07 * |
| tr_JointRegressor_sklar | 10 | 0.4217 | 0.002 | 0.015 | 7.9e-07 * |
| tr_JointRegressor_flow | 10 | 0.4242 | 0.0029 | 0.0175 | 3.2e-05 * |
| torch_MVN_MLP | 10 | 0.4255 | 0.0031 | 0.0188 | 0.00049 * |
| adapter_BinnedMarginals | 10 | 0.4272 | 0.0024 | 0.0206 | 1.2e-08 * |
| adapter_GaussianMarginals | 10 | 0.4275 | 0.0026 | 0.0209 | 1.3e-07 * |
| ladder_GaussianCopula | 10 | 0.4277 | 0.0023 | 0.021 | 1e-08 * |
| ladder_MixtureDependence | 10 | 0.4277 | 0.0026 | 0.021 | 3.7e-07 * |
| ladder_SchaakeShuffle | 10 | 0.4278 | 0.0024 | 0.0211 | 2.7e-09 * |
| ladder_FlowDependence | 10 | 0.4278 | 0.0027 | 0.0211 | 9.4e-08 * |
| ladder_Independence | 10 | 0.4286 | 0.0024 | 0.0219 | 6.8e-09 * |
| ladder_ConditionalGaussianCopula | 10 | 0.4291 | 0.0022 | 0.0225 | 6.5e-09 * |
| ladder_AffineGaussianCopula | 10 | 0.4302 | 0.0022 | 0.0235 | 1.2e-08 * |
| ladder_AffineIndependence | 10 | 0.4312 | 0.0022 | 0.0245 | 1.1e-08 * |
| adapter_SampleMarginals | 10 | 0.4313 | 0.0024 | 0.0246 | 2.4e-09 * |
| adapter_MixtureMarginals | 10 | 0.4329 | 0.0026 | 0.0262 | 1.5e-06 * |
| ngboost_MVN | 10 | 0.5223 | 0.0027 | 0.116 | 3e-12 * |
| baseline_UnconditionalGaussian | 10 | 1.161 | 0.0043 | 0.754 | 1.4e-17 * |

### ES on joint_nongauss (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **adapter_DensityEnsemble** | 10 | 844.7 | 4.7 | 0 | - |
| tr_JointRegressor_auto | 10 | 847.7 | 4.6 | 3 | 0.038 * |
| engression | 10 | 848.6 | 5.1 | 3.89 | 0.019 * |
| ladder_SchaakeShuffle | 10 | 856.4 | 4.8 | 11.8 | 0.00017 * |
| ladder_MixtureDependence | 10 | 856.9 | 4.7 | 12.2 | 8.8e-05 * |
| tr_JointRegressor_energy | 10 | 856.9 | 4.9 | 12.2 | 0.0002 * |
| adapter_BinnedMarginals | 10 | 857.2 | 4.7 | 12.5 | 3.7e-05 * |
| ladder_GaussianCopula | 10 | 857.5 | 4.7 | 12.8 | 3.5e-05 * |
| ladder_Independence | 10 | 857.5 | 4.7 | 12.8 | 3.5e-05 * |
| ladder_ConditionalGaussianCopula | 10 | 857.9 | 4.7 | 13.3 | 2.8e-05 * |
| adapter_MixtureMarginals | 10 | 857.9 | 5.1 | 13.3 | 8.3e-05 * |
| ladder_FlowDependence | 10 | 858 | 5 | 13.4 | 8.8e-05 * |
| ladder_AffineGaussianCopula | 10 | 858.5 | 4.7 | 13.8 | 1.2e-05 * |
| ladder_AffineIndependence | 10 | 858.5 | 4.7 | 13.8 | 1.2e-05 * |
| tr_JointRegressor_mixture | 10 | 859.5 | 4.9 | 14.9 | 3.5e-05 * |
| adapter_SampleMarginals | 10 | 861.1 | 4.7 | 16.4 | 6.8e-07 * |
| tr_JointRegressor_flow | 10 | 861.6 | 5.1 | 17 | 2.1e-05 * |
| adapter_GaussianMarginals | 10 | 863.2 | 4.9 | 18.6 | 2e-06 * |
| torch_MVN_MLP | 10 | 863.5 | 5 | 18.8 | 4.6e-07 * |
| tr_JointRegressor_sklar | 10 | 863.9 | 4.5 | 19.2 | 1.6e-06 * |
| adapter_CopulaSpline | 10 | 864.7 | 6.3 | 20 | 8.2e-05 * |
| tr_JointRegressor_gaussian | 10 | 865 | 5.1 | 20.4 | 5.3e-05 * |
| ngboost_MVN | 10 | 890.3 | 5.3 | 45.6 | 4.7e-09 * |
| baseline_UnconditionalGaussian | 10 | 1194 | 4.5 | 349 | 5.3e-14 * |

### ES on joint_nuisance_d32 (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **adapter_DensityEnsemble** | 10 | 2.602 | 0.012 | 0 | - |
| tr_JointRegressor_auto | 10 | 2.602 | 0.011 | 0.000102 | 0.98 |
| engression | 10 | 2.634 | 0.01 | 0.0322 | 0.0018 * |
| tr_JointRegressor_flow | 10 | 2.637 | 0.013 | 0.035 | 3.2e-05 * |
| tr_JointRegressor_energy | 10 | 2.639 | 0.01 | 0.0369 | 0.0012 * |
| ladder_SchaakeShuffle | 10 | 2.651 | 0.013 | 0.049 | 0.00011 * |
| adapter_BinnedMarginals | 10 | 2.653 | 0.012 | 0.0509 | 2.3e-05 * |
| adapter_GaussianMarginals | 10 | 2.654 | 0.012 | 0.0524 | 2.3e-05 * |
| ladder_GaussianCopula | 10 | 2.655 | 0.012 | 0.053 | 2e-05 * |
| ladder_ConditionalGaussianCopula | 10 | 2.656 | 0.012 | 0.0546 | 1.5e-05 * |
| ladder_AffineGaussianCopula | 10 | 2.657 | 0.012 | 0.0552 | 2.3e-05 * |
| ladder_FlowDependence | 10 | 2.661 | 0.013 | 0.0595 | 2.3e-05 * |
| adapter_MixtureMarginals | 10 | 2.665 | 0.011 | 0.0634 | 8.4e-06 * |
| tr_JointRegressor_mixture | 10 | 2.678 | 0.011 | 0.0759 | 1.5e-05 * |
| adapter_SampleMarginals | 10 | 2.679 | 0.011 | 0.077 | 2e-06 * |
| tr_JointRegressor_sklar | 10 | 2.68 | 0.013 | 0.0779 | 8.5e-06 * |
| ladder_MixtureDependence | 10 | 2.704 | 0.012 | 0.102 | 1.3e-06 * |
| adapter_CopulaSpline | 10 | 2.753 | 0.019 | 0.151 | 5.3e-06 * |
| ladder_Independence | 10 | 2.782 | 0.012 | 0.18 | 2.2e-09 * |
| ladder_AffineIndependence | 10 | 2.791 | 0.012 | 0.189 | 2.4e-09 * |
| torch_MVN_MLP | 10 | 3.033 | 0.035 | 0.431 | 8.5e-06 * |
| tr_JointRegressor_gaussian | 10 | 3.587 | 0.033 | 0.985 | 5.5e-09 * |
| baseline_UnconditionalGaussian | 10 | 5.122 | 0.0096 | 2.52 | 4.5e-18 * |

### ES on joint_nuisance_d8 (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 1.38 | 0.0061 | 0 | - |
| torch_MVN_MLP | 10 | 1.387 | 0.0046 | 0.00672 | 0.063 |
| adapter_DensityEnsemble | 10 | 1.388 | 0.0052 | 0.00786 | 0.0087 * |
| adapter_CopulaSpline | 10 | 1.388 | 0.0062 | 0.00828 | 0.0046 * |
| tr_JointRegressor_gaussian | 10 | 1.395 | 0.0061 | 0.0151 | 0.0016 * |
| tr_JointRegressor_flow | 10 | 1.406 | 0.0048 | 0.0261 | 0.00011 * |
| engression | 10 | 1.406 | 0.0055 | 0.0266 | 5e-06 * |
| tr_JointRegressor_mixture | 10 | 1.408 | 0.0064 | 0.0284 | 4.1e-06 * |
| tr_JointRegressor_energy | 10 | 1.414 | 0.0068 | 0.0336 | 5e-06 * |
| adapter_BinnedMarginals | 10 | 1.42 | 0.0075 | 0.0397 | 3.4e-06 * |
| ladder_GaussianCopula | 10 | 1.42 | 0.0075 | 0.0404 | 3.3e-06 * |
| adapter_GaussianMarginals | 10 | 1.42 | 0.0079 | 0.0405 | 5e-06 * |
| ladder_ConditionalGaussianCopula | 10 | 1.421 | 0.0074 | 0.0409 | 3.3e-06 * |
| ladder_SchaakeShuffle | 10 | 1.421 | 0.0079 | 0.041 | 5e-06 * |
| ladder_AffineGaussianCopula | 10 | 1.423 | 0.0075 | 0.0428 | 2.4e-06 * |
| ladder_MixtureDependence | 10 | 1.424 | 0.0077 | 0.0442 | 2.4e-06 * |
| adapter_MixtureMarginals | 10 | 1.427 | 0.0066 | 0.0472 | 2e-08 * |
| adapter_SampleMarginals | 10 | 1.43 | 0.0072 | 0.0498 | 4.3e-07 * |
| ladder_FlowDependence | 10 | 1.43 | 0.0067 | 0.0504 | 1.9e-07 * |
| tr_JointRegressor_sklar | 10 | 1.436 | 0.0075 | 0.0558 | 3.3e-06 * |
| ladder_Independence | 10 | 1.474 | 0.0074 | 0.0943 | 2.1e-09 * |
| ladder_AffineIndependence | 10 | 1.48 | 0.0076 | 0.0996 | 2.3e-09 * |
| ngboost_MVN | 10 | 1.775 | 0.0062 | 0.395 | 2.9e-14 * |
| baseline_UnconditionalGaussian | 10 | 2.809 | 0.0059 | 1.43 | 1.6e-16 * |

### ES on mt_enb (resampled splits, n_test/n_train = 0.38)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **adapter_DensityEnsemble** | 10 | 0.8608 | 0.026 | 0 | - |
| adapter_CopulaSpline | 10 | 0.9022 | 0.029 | 0.0414 | 1 |
| tr_JointRegressor_auto | 10 | 0.9083 | 0.034 | 0.0476 | 1 |
| ladder_SchaakeShuffle | 10 | 0.9348 | 0.037 | 0.074 | 1 |
| adapter_BinnedMarginals | 10 | 0.937 | 0.037 | 0.0763 | 1 |
| ladder_GaussianCopula | 10 | 0.9384 | 0.037 | 0.0776 | 1 |
| ladder_Independence | 10 | 0.9417 | 0.037 | 0.0809 | 1 |
| tr_JointRegressor_cv5 | 10 | 0.947 | 0.042 | 0.0863 | 1 |
| adapter_SampleMarginals | 10 | 0.9493 | 0.037 | 0.0885 | 1 |
| ladder_FlowDependence | 10 | 0.9507 | 0.039 | 0.0899 | 1 |
| adapter_GaussianMarginals | 10 | 0.9596 | 0.038 | 0.0988 | 1 |
| ladder_AffineGaussianCopula | 10 | 0.9712 | 0.041 | 0.11 | 1 |
| ladder_MixtureDependence | 10 | 0.9716 | 0.039 | 0.111 | 1 |
| ladder_AffineIndependence | 10 | 0.9769 | 0.042 | 0.116 | 1 |
| ladder_ConditionalGaussianCopula | 10 | 0.9793 | 0.035 | 0.119 | 1 |
| tr_JointRegressor_flow | 10 | 1.002 | 0.078 | 0.142 | 1 |
| adapter_MixtureMarginals | 10 | 1.156 | 0.068 | 0.295 | 0.95 |
| ngboost_MVN | 10 | 1.179 | 0.031 | 0.318 | 0.0052 * |
| tr_JointRegressor_energy | 10 | 1.361 | 0.19 | 0.5 | 1 |
| tr_JointRegressor_sklar | 10 | 1.487 | 0.1 | 0.626 | 0.24 |
| tr_JointRegressor_mixture | 10 | 1.519 | 0.12 | 0.658 | 0.43 |
| engression | 10 | 1.664 | 0.043 | 0.803 | 7.1e-06 * |
| torch_MVN_MLP | 10 | 1.935 | 0.046 | 1.07 | 1.4e-06 * |
| tr_JointRegressor_gaussian | 10 | 2.009 | 0.055 | 1.15 | 3.5e-06 * |
| baseline_UnconditionalGaussian | 10 | 8.233 | 0.064 | 7.37 | 4.8e-11 * |

### ES on mt_jura (resampled splits, n_test/n_train = 0.37)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_cv5** | 10 | 5.234 | 0.39 | 0 | - |
| adapter_DensityEnsemble | 10 | 5.253 | 0.35 | 0.0194 | 1 |
| tr_JointRegressor_auto | 10 | 5.349 | 0.42 | 0.115 | 1 |
| adapter_MixtureMarginals | 10 | 5.572 | 0.34 | 0.338 | 1 |
| adapter_CopulaSpline | 10 | 5.6 | 0.4 | 0.366 | 1 |
| tr_JointRegressor_flow | 10 | 5.668 | 0.42 | 0.434 | 1 |
| tr_JointRegressor_mixture | 10 | 5.673 | 0.42 | 0.44 | 1 |
| adapter_GaussianMarginals | 10 | 5.763 | 0.57 | 0.529 | 1 |
| ladder_GaussianCopula | 10 | 5.809 | 0.49 | 0.575 | 1 |
| adapter_BinnedMarginals | 10 | 5.809 | 0.49 | 0.576 | 1 |
| engression | 10 | 5.815 | 0.42 | 0.582 | 1 |
| ladder_SchaakeShuffle | 10 | 5.815 | 0.51 | 0.582 | 1 |
| ladder_Independence | 10 | 5.815 | 0.5 | 0.582 | 1 |
| adapter_SampleMarginals | 10 | 5.823 | 0.47 | 0.59 | 1 |
| ladder_AffineGaussianCopula | 10 | 5.842 | 0.46 | 0.608 | 1 |
| ladder_AffineIndependence | 10 | 5.85 | 0.46 | 0.617 | 1 |
| tr_JointRegressor_energy | 10 | 5.913 | 0.35 | 0.679 | 0.85 |
| tr_JointRegressor_sklar | 10 | 5.924 | 0.51 | 0.69 | 1 |
| ladder_ConditionalGaussianCopula | 10 | 6.046 | 0.49 | 0.812 | 1 |
| torch_MVN_MLP | 10 | 6.09 | 0.36 | 0.856 | 1 |
| ladder_FlowDependence | 10 | 6.1 | 0.72 | 0.866 | 1 |
| ladder_MixtureDependence | 10 | 6.137 | 0.49 | 0.904 | 1 |
| tr_JointRegressor_gaussian | 10 | 6.195 | 0.57 | 0.961 | 1 |
| ngboost_MVN | 10 | 6.295 | 0.43 | 1.06 | 1 |
| baseline_UnconditionalGaussian | 10 | 11.31 | 0.54 | 6.07 | 4.2e-05 * |

### ES on mt_rf1 (resampled splits, n_test/n_train = 0.21)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 3.235 | 0.11 | 0 | - |
| adapter_DensityEnsemble | 10 | 3.543 | 0.15 | 0.308 | 1 |
| tr_JointRegressor_sklar | 10 | 3.545 | 0.2 | 0.31 | 1 |
| tr_JointRegressor_energy | 10 | 3.57 | 0.037 | 0.335 | 1 |
| tr_JointRegressor_flow | 10 | 4.158 | 0.17 | 0.923 | 0.14 |
| adapter_GaussianMarginals | 10 | 4.261 | 0.16 | 1.03 | 0.044 * |
| ladder_FlowDependence | 10 | 4.344 | 0.17 | 1.11 | 0.044 * |
| adapter_BinnedMarginals | 10 | 4.353 | 0.16 | 1.12 | 0.041 * |
| ladder_SchaakeShuffle | 10 | 4.36 | 0.16 | 1.12 | 0.041 * |
| ladder_GaussianCopula | 10 | 4.378 | 0.16 | 1.14 | 0.041 * |
| ladder_AffineGaussianCopula | 10 | 4.398 | 0.17 | 1.16 | 0.041 * |
| ladder_Independence | 10 | 4.403 | 0.16 | 1.17 | 0.041 * |
| ladder_AffineIndependence | 10 | 4.424 | 0.17 | 1.19 | 0.039 * |
| ladder_ConditionalGaussianCopula | 10 | 4.426 | 0.16 | 1.19 | 0.033 * |
| ladder_MixtureDependence | 10 | 4.453 | 0.17 | 1.22 | 0.039 * |
| adapter_SampleMarginals | 10 | 4.521 | 0.16 | 1.29 | 0.027 * |
| engression | 10 | 4.839 | 0.15 | 1.6 | 0.0046 * |
| adapter_MixtureMarginals | 10 | 5.022 | 1.2 | 1.79 | 1 |
| tr_JointRegressor_mixture | 10 | 5.625 | 1 | 2.39 | 1 |
| tr_JointRegressor_gaussian | 10 | 13.04 | 5.3 | 9.8 | 1 |
| adapter_CopulaSpline | 7 | 13.53 | 1.5 | 10.3 | 0.059 |
| torch_MVN_MLP | 6 | 18.99 | 3.2 | 15.8 | 0.18 |
| baseline_UnconditionalGaussian | 10 | 60.84 | 0.27 | 57.6 | 2.5e-14 * |
| ngboost_MVN | 10 | 2.828e+04 | 1.2e+04 | 2.83e+04 | 1 |

### ES on mt_scm20d (resampled splits, n_test/n_train = 0.21)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **engression** | 10 | 229.6 | 1.7 | 0 | - |
| ladder_GaussianCopula | 10 | 241 | 1.6 | 11.4 | 0.0033 * |
| adapter_BinnedMarginals | 10 | 241.1 | 1.7 | 11.5 | 0.0033 * |
| ladder_Independence | 10 | 241.6 | 1.6 | 11.9 | 0.003 * |
| adapter_SampleMarginals | 10 | 241.8 | 1.6 | 12.2 | 0.0027 * |
| ladder_SchaakeShuffle | 10 | 242.1 | 1.7 | 12.5 | 0.0022 * |
| ladder_FlowDependence | 10 | 246.6 | 1.9 | 17 | 0.0033 * |
| adapter_GaussianMarginals | 10 | 249.8 | 2.1 | 20.1 | 0.00072 * |
| adapter_MixtureMarginals | 10 | 253 | 3.2 | 23.3 | 0.0049 * |
| ladder_MixtureDependence | 10 | 259.3 | 2.4 | 29.6 | 0.0015 * |
| ladder_AffineGaussianCopula | 10 | 263.5 | 2.7 | 33.9 | 0.0012 * |
| tr_JointRegressor_energy | 10 | 264.3 | 2.5 | 34.7 | 0.00047 * |
| adapter_DensityEnsemble | 10 | 267.8 | 1.5 | 38.2 | 1.7e-05 * |
| ladder_ConditionalGaussianCopula | 10 | 276.9 | 3.3 | 47.3 | 0.00068 * |
| ladder_AffineIndependence | 10 | 278.2 | 3.4 | 48.6 | 0.0006 * |
| tr_JointRegressor_auto | 10 | 278.8 | 1.5 | 49.2 | 2e-06 * |
| tr_JointRegressor_sklar | 10 | 290.2 | 3.4 | 60.6 | 1.2e-05 * |
| tr_JointRegressor_flow | 10 | 301.7 | 3.5 | 72.1 | 3.7e-05 * |
| tr_JointRegressor_mixture | 10 | 355.1 | 4.9 | 126 | 2.9e-07 * |
| adapter_CopulaSpline | 10 | 357.1 | 4.2 | 128 | 2.9e-07 * |
| tr_JointRegressor_gaussian | 10 | 417.2 | 2.8 | 188 | 1.5e-09 * |
| torch_MVN_MLP | 10 | 429.1 | 2.1 | 199 | 8.8e-11 * |
| baseline_UnconditionalGaussian | 10 | 691.4 | 2.2 | 462 | 1.3e-13 * |
| ngboost_MVN | 10 | 1956 | 1.4e+03 | 1.73e+03 | 0.51 |

## VS

10 datasets (joint_gauss_xcorr, joint_heavy_tail, joint_missing, joint_nongauss, joint_nuisance_d32, joint_nuisance_d8, mt_enb, mt_jura, mt_rf1, mt_scm20d), 23 methods; Friedman chi2 = 120.1 (p = 1.7e-15), Iman-Davenport F = 10.82 (p = 1.2e-23), Nemenyi CD = 11.
Not on every dataset, so not ranked: ngboost_MVN, tr_JointRegressor_cv5.

| Method | Mean rank | Best on | Not worse on | Wilcoxon-Holm p vs top |
|:--|--:|--:|--:|--:|
| tr_JointRegressor_auto | 2.60 | 4 | 9 / 10 | - |
| adapter_DensityEnsemble | 3.30 | 4 | 8 / 10 | 0.76 |
| engression | 6.10 | 1 | 7 / 10 | 0.76 |
| tr_JointRegressor_energy | 7.30 | 0 | 3 / 10 | 0.043 |
| adapter_BinnedMarginals | 7.50 | 0 | 3 / 10 | 0.76 |
| ladder_SchaakeShuffle | 7.70 | 0 | 3 / 10 | 0.76 |
| ladder_GaussianCopula | 8.90 | 0 | 3 / 10 | 0.76 |
| adapter_GaussianMarginals | 9.00 | 0 | 3 / 10 | 0.76 |
| tr_JointRegressor_flow | 9.40 | 0 | 3 / 10 | 0.043 |
| ladder_FlowDependence | 10.30 | 1 | 3 / 10 | 0.76 |
| ladder_Independence | 12.50 | 0 | 3 / 10 | 0.76 |
| ladder_MixtureDependence | 13.20 | 0 | 3 / 10 | 0.043 |
| adapter_CopulaSpline | 13.30 | 0 | 3 / 10 | 0.043 |
| ladder_ConditionalGaussianCopula | 13.70 | 0 | 3 / 10 | 0.043 |
| ladder_AffineGaussianCopula | 14.70 | 0 | 3 / 10 | 0.043 |
| tr_JointRegressor_mixture | 15.10 | 0 | 3 / 10 | 0.043 |
| adapter_SampleMarginals | 15.20 | 0 | 3 / 10 | 0.76 |
| adapter_MixtureMarginals | 16.00 | 0 | 3 / 10 | 0.043 |
| tr_JointRegressor_gaussian | 16.20 | 0 | 3 / 10 | 0.043 |
| torch_MVN_MLP | 16.40 | 0 | 5 / 10 | 0.043 |
| tr_JointRegressor_sklar | 16.60 | 0 | 3 / 10 | 0.043 |
| ladder_AffineIndependence | 18.00 | 0 | 3 / 10 | 0.043 |
| baseline_UnconditionalGaussian | 23.00 | 0 | 0 / 10 | 0.043 |

### VS on joint_gauss_xcorr (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **adapter_DensityEnsemble** | 10 | 0.1486 | 0.0022 | 0 | - |
| tr_JointRegressor_auto | 10 | 0.1491 | 0.0017 | 0.000489 | 0.5 |
| engression | 10 | 0.151 | 0.002 | 0.00236 | 0.072 |
| torch_MVN_MLP | 10 | 0.1524 | 0.002 | 0.00375 | 0.0022 * |
| ladder_FlowDependence | 10 | 0.1532 | 0.0022 | 0.00461 | 0.00073 * |
| tr_JointRegressor_energy | 10 | 0.1533 | 0.0021 | 0.00465 | 0.0011 * |
| tr_JointRegressor_gaussian | 10 | 0.1535 | 0.002 | 0.00488 | 5e-05 * |
| ladder_MixtureDependence | 10 | 0.1536 | 0.0021 | 0.00498 | 0.00051 * |
| adapter_GaussianMarginals | 10 | 0.1537 | 0.0023 | 0.00506 | 3e-05 * |
| ladder_ConditionalGaussianCopula | 10 | 0.1538 | 0.002 | 0.0052 | 0.00064 * |
| adapter_BinnedMarginals | 10 | 0.154 | 0.0022 | 0.00543 | 3.7e-05 * |
| ladder_SchaakeShuffle | 10 | 0.1541 | 0.0022 | 0.00548 | 4.4e-05 * |
| ladder_GaussianCopula | 10 | 0.1543 | 0.0022 | 0.00565 | 3.8e-05 * |
| tr_JointRegressor_flow | 10 | 0.1544 | 0.002 | 0.00583 | 0.00064 * |
| ladder_Independence | 10 | 0.155 | 0.0022 | 0.00638 | 4.3e-05 * |
| adapter_CopulaSpline | 10 | 0.155 | 0.002 | 0.0064 | 6.8e-05 * |
| ladder_AffineGaussianCopula | 10 | 0.1551 | 0.0022 | 0.00652 | 6e-05 * |
| ladder_AffineIndependence | 10 | 0.156 | 0.0022 | 0.00736 | 6.8e-05 * |
| adapter_SampleMarginals | 10 | 0.1563 | 0.0022 | 0.00771 | 2.6e-05 * |
| adapter_MixtureMarginals | 10 | 0.1565 | 0.0017 | 0.00786 | 8.5e-06 * |
| tr_JointRegressor_mixture | 10 | 0.1572 | 0.0015 | 0.00864 | 0.00026 * |
| tr_JointRegressor_sklar | 10 | 0.159 | 0.0021 | 0.0104 | 1.6e-06 * |
| ngboost_MVN | 10 | 0.2407 | 0.002 | 0.0921 | 1.2e-11 * |
| baseline_UnconditionalGaussian | 10 | 0.5754 | 0.0041 | 0.427 | 4e-13 * |

### VS on joint_heavy_tail (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 0.7151 | 0.01 | 0 | - |
| engression | 10 | 0.7158 | 0.01 | 0.000708 | 0.78 |
| adapter_DensityEnsemble | 10 | 0.7165 | 0.0095 | 0.00139 | 0.78 |
| tr_JointRegressor_energy | 10 | 0.7236 | 0.011 | 0.0085 | 0.012 * |
| ladder_SchaakeShuffle | 10 | 0.7263 | 0.011 | 0.0112 | 0.00024 * |
| adapter_BinnedMarginals | 10 | 0.7277 | 0.011 | 0.0126 | 2.1e-05 * |
| ladder_GaussianCopula | 10 | 0.7286 | 0.01 | 0.0135 | 6.3e-06 * |
| adapter_GaussianMarginals | 10 | 0.7296 | 0.012 | 0.0145 | 0.00035 * |
| ladder_Independence | 10 | 0.7305 | 0.011 | 0.0154 | 1.6e-05 * |
| ladder_FlowDependence | 10 | 0.7308 | 0.0097 | 0.0157 | 6.7e-05 * |
| ladder_MixtureDependence | 10 | 0.7337 | 0.0091 | 0.0186 | 1.5e-05 * |
| adapter_MixtureMarginals | 10 | 0.7354 | 0.011 | 0.0203 | 2.1e-05 * |
| tr_JointRegressor_flow | 10 | 0.7363 | 0.0089 | 0.0212 | 2.1e-05 * |
| adapter_CopulaSpline | 10 | 0.7383 | 0.011 | 0.0232 | 1e-05 * |
| ladder_ConditionalGaussianCopula | 10 | 0.7392 | 0.0097 | 0.0241 | 3.2e-05 * |
| ladder_AffineGaussianCopula | 10 | 0.7394 | 0.0095 | 0.0243 | 4.2e-06 * |
| adapter_SampleMarginals | 10 | 0.7398 | 0.0095 | 0.0247 | 1.8e-06 * |
| ladder_AffineIndependence | 10 | 0.741 | 0.0099 | 0.0259 | 1.3e-06 * |
| tr_JointRegressor_sklar | 10 | 0.7436 | 0.0095 | 0.0285 | 9e-05 * |
| tr_JointRegressor_mixture | 10 | 0.7496 | 0.0097 | 0.0345 | 2.3e-06 * |
| tr_JointRegressor_gaussian | 10 | 0.7973 | 0.027 | 0.0822 | 0.033 * |
| torch_MVN_MLP | 10 | 0.8152 | 0.037 | 0.1 | 0.058 |
| ngboost_MVN | 10 | 0.9594 | 0.011 | 0.244 | 3.4e-10 * |
| baseline_UnconditionalGaussian | 10 | 1.286 | 0.011 | 0.571 | 2.9e-13 * |

### VS on joint_missing (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 0.1503 | 0.0012 | 0 | - |
| adapter_DensityEnsemble | 10 | 0.1515 | 0.0016 | 0.00125 | 0.22 |
| tr_JointRegressor_energy | 10 | 0.1526 | 0.0017 | 0.00232 | 0.038 * |
| engression | 10 | 0.153 | 0.0017 | 0.00272 | 0.038 * |
| tr_JointRegressor_gaussian | 10 | 0.1534 | 0.0013 | 0.00315 | 0.026 * |
| adapter_CopulaSpline | 10 | 0.1545 | 0.0018 | 0.00417 | 0.034 * |
| tr_JointRegressor_mixture | 10 | 0.1567 | 0.0012 | 0.0064 | 0.00017 * |
| tr_JointRegressor_sklar | 10 | 0.1588 | 0.0013 | 0.00849 | 8.2e-05 * |
| tr_JointRegressor_flow | 10 | 0.1604 | 0.0027 | 0.0101 | 0.0017 * |
| adapter_GaussianMarginals | 10 | 0.1623 | 0.0018 | 0.012 | 1.8e-05 * |
| adapter_BinnedMarginals | 10 | 0.1633 | 0.0017 | 0.013 | 3.5e-06 * |
| ladder_FlowDependence | 10 | 0.1634 | 0.0016 | 0.0131 | 1e-06 * |
| ladder_MixtureDependence | 10 | 0.1634 | 0.0017 | 0.0131 | 6.7e-06 * |
| ladder_SchaakeShuffle | 10 | 0.1634 | 0.0018 | 0.0131 | 6.9e-06 * |
| ladder_GaussianCopula | 10 | 0.1635 | 0.0017 | 0.0132 | 2.7e-06 * |
| ladder_Independence | 10 | 0.164 | 0.0017 | 0.0137 | 2.1e-06 * |
| ladder_ConditionalGaussianCopula | 10 | 0.1643 | 0.0014 | 0.014 | 4.5e-06 * |
| torch_MVN_MLP | 10 | 0.1651 | 0.0028 | 0.0148 | 0.0023 * |
| ladder_AffineGaussianCopula | 10 | 0.1657 | 0.0016 | 0.0154 | 1e-06 * |
| adapter_SampleMarginals | 10 | 0.166 | 0.0017 | 0.0157 | 5.4e-07 * |
| ladder_AffineIndependence | 10 | 0.1663 | 0.0017 | 0.016 | 8e-07 * |
| adapter_MixtureMarginals | 10 | 0.1678 | 0.0016 | 0.0176 | 1.1e-05 * |
| ngboost_MVN | 10 | 0.2457 | 0.0016 | 0.0954 | 4e-11 * |
| baseline_UnconditionalGaussian | 10 | 0.5819 | 0.0029 | 0.432 | 3.1e-15 * |

### VS on joint_nongauss (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **adapter_DensityEnsemble** | 10 | 454.7 | 3.4 | 0 | - |
| tr_JointRegressor_auto | 10 | 456.2 | 4.2 | 1.53 | 0.33 |
| engression | 10 | 457.2 | 4.3 | 2.51 | 0.17 |
| ladder_SchaakeShuffle | 10 | 461.4 | 3.9 | 6.73 | 0.0015 * |
| adapter_BinnedMarginals | 10 | 461.9 | 4 | 7.17 | 0.0016 * |
| ladder_GaussianCopula | 10 | 462.2 | 3.9 | 7.47 | 0.0009 * |
| ladder_MixtureDependence | 10 | 462.2 | 4.1 | 7.55 | 0.0058 * |
| ladder_Independence | 10 | 462.3 | 3.9 | 7.59 | 0.00082 * |
| tr_JointRegressor_energy | 10 | 462.3 | 5 | 7.65 | 0.026 * |
| ladder_ConditionalGaussianCopula | 10 | 462.4 | 3.8 | 7.69 | 0.00082 * |
| adapter_MixtureMarginals | 10 | 462.6 | 4.2 | 7.93 | 0.0067 * |
| ladder_FlowDependence | 10 | 462.6 | 4 | 7.95 | 0.0053 * |
| ladder_AffineGaussianCopula | 10 | 462.8 | 3.8 | 8.15 | 0.0005 * |
| ladder_AffineIndependence | 10 | 463.1 | 3.8 | 8.36 | 0.00041 * |
| tr_JointRegressor_mixture | 10 | 463.8 | 3.8 | 9.15 | 0.0016 * |
| tr_JointRegressor_flow | 10 | 465.1 | 4.8 | 10.4 | 0.0023 * |
| adapter_SampleMarginals | 10 | 466.1 | 3.6 | 11.4 | 1.7e-06 * |
| tr_JointRegressor_sklar | 10 | 466.3 | 3.5 | 11.6 | 0.0002 * |
| torch_MVN_MLP | 10 | 466.6 | 4 | 11.9 | 0.00082 * |
| adapter_GaussianMarginals | 10 | 467 | 4.2 | 12.3 | 0.00017 * |
| tr_JointRegressor_gaussian | 10 | 467.1 | 4.4 | 12.4 | 0.0053 * |
| adapter_CopulaSpline | 10 | 467.6 | 4.4 | 12.9 | 0.00041 * |
| ngboost_MVN | 10 | 483.8 | 4.8 | 29.1 | 6.8e-06 * |
| baseline_UnconditionalGaussian | 10 | 575.2 | 3.8 | 121 | 3.3e-10 * |

### VS on joint_nuisance_d32 (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **adapter_DensityEnsemble** | 10 | 60.83 | 0.3 | 0 | - |
| tr_JointRegressor_auto | 10 | 60.85 | 0.28 | 0.0123 | 0.9 |
| engression | 10 | 61.72 | 0.26 | 0.883 | 0.0018 * |
| tr_JointRegressor_energy | 10 | 61.84 | 0.27 | 1.01 | 0.0015 * |
| tr_JointRegressor_flow | 10 | 61.95 | 0.34 | 1.11 | 3.3e-05 * |
| ladder_SchaakeShuffle | 10 | 62.11 | 0.33 | 1.27 | 0.00019 * |
| adapter_BinnedMarginals | 10 | 62.17 | 0.31 | 1.34 | 3.3e-05 * |
| ladder_GaussianCopula | 10 | 62.21 | 0.31 | 1.38 | 3.2e-05 * |
| adapter_GaussianMarginals | 10 | 62.24 | 0.32 | 1.41 | 3.3e-05 * |
| ladder_ConditionalGaussianCopula | 10 | 62.29 | 0.3 | 1.46 | 2.5e-05 * |
| ladder_AffineGaussianCopula | 10 | 62.3 | 0.31 | 1.47 | 3.2e-05 * |
| ladder_FlowDependence | 10 | 62.42 | 0.32 | 1.59 | 3.3e-05 * |
| tr_JointRegressor_mixture | 10 | 62.51 | 0.29 | 1.68 | 3.3e-05 * |
| adapter_MixtureMarginals | 10 | 62.59 | 0.29 | 1.75 | 6.5e-06 * |
| ladder_MixtureDependence | 10 | 62.73 | 0.3 | 1.9 | 2.4e-05 * |
| adapter_SampleMarginals | 10 | 62.82 | 0.28 | 1.98 | 4.5e-06 * |
| tr_JointRegressor_sklar | 10 | 62.97 | 0.34 | 2.13 | 8.2e-06 * |
| ladder_Independence | 10 | 64.16 | 0.32 | 3.33 | 8.6e-08 * |
| ladder_AffineIndependence | 10 | 64.3 | 0.32 | 3.47 | 8.6e-08 * |
| adapter_CopulaSpline | 10 | 65.26 | 0.54 | 4.43 | 5e-06 * |
| torch_MVN_MLP | 10 | 72.93 | 0.96 | 12.1 | 8.2e-06 * |
| tr_JointRegressor_gaussian | 10 | 88.01 | 0.83 | 27.2 | 3.8e-09 * |
| baseline_UnconditionalGaussian | 10 | 108.6 | 0.24 | 47.8 | 1.3e-16 * |

### VS on joint_nuisance_d8 (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 3.764 | 0.028 | 0 | - |
| adapter_CopulaSpline | 10 | 3.784 | 0.028 | 0.0196 | 0.023 * |
| torch_MVN_MLP | 10 | 3.788 | 0.023 | 0.0231 | 0.052 |
| adapter_DensityEnsemble | 10 | 3.79 | 0.025 | 0.0252 | 0.01 * |
| tr_JointRegressor_gaussian | 10 | 3.809 | 0.025 | 0.0448 | 0.0092 * |
| engression | 10 | 3.848 | 0.026 | 0.0832 | 1.8e-05 * |
| tr_JointRegressor_flow | 10 | 3.857 | 0.023 | 0.093 | 4.4e-05 * |
| tr_JointRegressor_energy | 10 | 3.867 | 0.028 | 0.102 | 2e-05 * |
| tr_JointRegressor_mixture | 10 | 3.874 | 0.026 | 0.109 | 3.7e-06 * |
| adapter_BinnedMarginals | 10 | 3.878 | 0.031 | 0.113 | 1.5e-05 * |
| adapter_GaussianMarginals | 10 | 3.879 | 0.033 | 0.114 | 2.5e-05 * |
| ladder_GaussianCopula | 10 | 3.881 | 0.031 | 0.117 | 1.3e-05 * |
| ladder_SchaakeShuffle | 10 | 3.884 | 0.033 | 0.12 | 2.2e-05 * |
| ladder_ConditionalGaussianCopula | 10 | 3.888 | 0.032 | 0.124 | 1.5e-05 * |
| ladder_AffineGaussianCopula | 10 | 3.893 | 0.031 | 0.129 | 7.1e-06 * |
| ladder_MixtureDependence | 10 | 3.901 | 0.035 | 0.136 | 2e-05 * |
| adapter_MixtureMarginals | 10 | 3.909 | 0.028 | 0.144 | 5.8e-08 * |
| ladder_FlowDependence | 10 | 3.911 | 0.03 | 0.147 | 5.2e-07 * |
| adapter_SampleMarginals | 10 | 3.92 | 0.031 | 0.156 | 1.2e-06 * |
| tr_JointRegressor_sklar | 10 | 3.933 | 0.03 | 0.169 | 8.7e-06 * |
| ladder_Independence | 10 | 4.027 | 0.034 | 0.263 | 3.9e-08 * |
| ladder_AffineIndependence | 10 | 4.044 | 0.034 | 0.28 | 3.7e-08 * |
| ngboost_MVN | 10 | 4.946 | 0.036 | 1.18 | 5.6e-12 * |
| baseline_UnconditionalGaussian | 10 | 6.641 | 0.025 | 2.88 | 3.3e-14 * |

### VS on mt_enb (resampled splits, n_test/n_train = 0.38)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **ladder_FlowDependence** | 10 | 0.1865 | 0.013 | 0 | - |
| ladder_SchaakeShuffle | 10 | 0.1879 | 0.014 | 0.0014 | 1 |
| adapter_GaussianMarginals | 10 | 0.1884 | 0.013 | 0.00191 | 1 |
| tr_JointRegressor_auto | 10 | 0.1907 | 0.0091 | 0.00422 | 1 |
| adapter_BinnedMarginals | 10 | 0.1915 | 0.014 | 0.00497 | 1 |
| tr_JointRegressor_cv5 | 10 | 0.1925 | 0.0078 | 0.00605 | 1 |
| ngboost_MVN | 10 | 0.1931 | 0.0057 | 0.00655 | 1 |
| ladder_GaussianCopula | 10 | 0.1935 | 0.014 | 0.007 | 1 |
| adapter_DensityEnsemble | 10 | 0.1964 | 0.0075 | 0.00986 | 1 |
| tr_JointRegressor_flow | 10 | 0.1992 | 0.014 | 0.0127 | 1 |
| adapter_CopulaSpline | 10 | 0.1995 | 0.011 | 0.013 | 1 |
| ladder_Independence | 10 | 0.2006 | 0.015 | 0.0141 | 1 |
| adapter_SampleMarginals | 10 | 0.2028 | 0.015 | 0.0163 | 1 |
| torch_MVN_MLP | 10 | 0.2161 | 0.01 | 0.0296 | 1 |
| ladder_ConditionalGaussianCopula | 10 | 0.2177 | 0.017 | 0.0312 | 1 |
| ladder_MixtureDependence | 10 | 0.2209 | 0.017 | 0.0344 | 1 |
| ladder_AffineGaussianCopula | 10 | 0.2213 | 0.019 | 0.0348 | 1 |
| tr_JointRegressor_mixture | 10 | 0.2226 | 0.012 | 0.0361 | 1 |
| tr_JointRegressor_gaussian | 10 | 0.2228 | 0.01 | 0.0363 | 1 |
| tr_JointRegressor_energy | 10 | 0.2303 | 0.014 | 0.0438 | 1 |
| engression | 10 | 0.2374 | 0.0099 | 0.0509 | 1 |
| ladder_AffineIndependence | 10 | 0.2385 | 0.023 | 0.052 | 1 |
| adapter_MixtureMarginals | 10 | 0.2687 | 0.019 | 0.0822 | 1 |
| tr_JointRegressor_sklar | 10 | 0.3252 | 0.029 | 0.139 | 1 |
| baseline_UnconditionalGaussian | 10 | 0.3301 | 0.012 | 0.144 | 0.016 * |

### VS on mt_jura (resampled splits, n_test/n_train = 0.37)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **adapter_DensityEnsemble** | 10 | 2.325 | 0.23 | 0 | - |
| tr_JointRegressor_cv5 | 10 | 2.39 | 0.28 | 0.0656 | 1 |
| tr_JointRegressor_auto | 10 | 2.403 | 0.28 | 0.0783 | 1 |
| tr_JointRegressor_flow | 10 | 2.48 | 0.26 | 0.155 | 1 |
| adapter_GaussianMarginals | 10 | 2.563 | 0.27 | 0.238 | 1 |
| adapter_CopulaSpline | 10 | 2.593 | 0.3 | 0.268 | 1 |
| tr_JointRegressor_energy | 10 | 2.597 | 0.2 | 0.272 | 1 |
| ladder_SchaakeShuffle | 10 | 2.622 | 0.25 | 0.297 | 1 |
| ladder_GaussianCopula | 10 | 2.642 | 0.26 | 0.317 | 1 |
| adapter_BinnedMarginals | 10 | 2.644 | 0.26 | 0.319 | 1 |
| ladder_Independence | 10 | 2.654 | 0.26 | 0.329 | 1 |
| adapter_SampleMarginals | 10 | 2.665 | 0.26 | 0.34 | 1 |
| tr_JointRegressor_mixture | 10 | 2.667 | 0.32 | 0.342 | 1 |
| adapter_MixtureMarginals | 10 | 2.694 | 0.26 | 0.369 | 1 |
| engression | 10 | 2.699 | 0.28 | 0.374 | 1 |
| ngboost_MVN | 10 | 2.716 | 0.22 | 0.391 | 1 |
| ladder_AffineGaussianCopula | 10 | 2.743 | 0.27 | 0.418 | 1 |
| ladder_AffineIndependence | 10 | 2.76 | 0.27 | 0.436 | 1 |
| ladder_ConditionalGaussianCopula | 10 | 2.883 | 0.35 | 0.558 | 1 |
| ladder_FlowDependence | 10 | 2.932 | 0.46 | 0.607 | 1 |
| ladder_MixtureDependence | 10 | 2.937 | 0.31 | 0.612 | 1 |
| tr_JointRegressor_sklar | 10 | 3.025 | 0.41 | 0.7 | 1 |
| torch_MVN_MLP | 10 | 3.135 | 0.36 | 0.81 | 1 |
| tr_JointRegressor_gaussian | 10 | 3.272 | 0.54 | 0.947 | 1 |
| baseline_UnconditionalGaussian | 10 | 9.091 | 0.6 | 6.77 | 0.0018 * |

### VS on mt_rf1 (resampled splits, n_test/n_train = 0.21)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 1.66 | 0.1 | 0 | - |
| tr_JointRegressor_energy | 10 | 1.664 | 0.027 | 0.00356 | 1 |
| tr_JointRegressor_sklar | 10 | 1.857 | 0.19 | 0.197 | 1 |
| tr_JointRegressor_flow | 10 | 2.229 | 0.15 | 0.569 | 0.46 |
| adapter_DensityEnsemble | 10 | 2.559 | 0.27 | 0.899 | 0.61 |
| engression | 10 | 3.179 | 0.28 | 1.52 | 0.14 |
| adapter_GaussianMarginals | 10 | 3.662 | 0.4 | 2 | 0.14 |
| ladder_FlowDependence | 10 | 3.701 | 0.4 | 2.04 | 0.14 |
| adapter_BinnedMarginals | 10 | 3.706 | 0.4 | 2.05 | 0.14 |
| ladder_SchaakeShuffle | 10 | 3.727 | 0.4 | 2.07 | 0.14 |
| ladder_GaussianCopula | 10 | 3.728 | 0.4 | 2.07 | 0.14 |
| ladder_AffineGaussianCopula | 10 | 3.746 | 0.41 | 2.09 | 0.14 |
| ladder_Independence | 10 | 3.748 | 0.41 | 2.09 | 0.14 |
| ladder_AffineIndependence | 10 | 3.767 | 0.41 | 2.11 | 0.14 |
| ladder_ConditionalGaussianCopula | 10 | 3.842 | 0.42 | 2.18 | 0.14 |
| adapter_SampleMarginals | 10 | 3.853 | 0.41 | 2.19 | 0.12 |
| ladder_MixtureDependence | 10 | 3.855 | 0.4 | 2.2 | 0.12 |
| tr_JointRegressor_mixture | 10 | 4.045 | 1.1 | 2.38 | 1 |
| adapter_MixtureMarginals | 10 | 4.121 | 1.3 | 2.46 | 1 |
| adapter_CopulaSpline | 7 | 14.14 | 2.7 | 12.5 | 0.28 |
| tr_JointRegressor_gaussian | 10 | 16.95 | 11 | 15.3 | 1 |
| torch_MVN_MLP | 6 | 22.93 | 5.3 | 21.3 | 0.41 |
| baseline_UnconditionalGaussian | 10 | 113.1 | 0.77 | 111 | 6.3e-13 * |
| ngboost_MVN | 10 | 5.73e+05 | 2.4e+05 | 5.73e+05 | 1 |

### VS on mt_scm20d (resampled splits, n_test/n_train = 0.21)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **engression** | 10 | 1340 | 9.3 | 0 | - |
| adapter_BinnedMarginals | 10 | 1394 | 10 | 54.1 | 0.003 * |
| ladder_GaussianCopula | 10 | 1396 | 10 | 55.4 | 0.003 * |
| ladder_SchaakeShuffle | 10 | 1398 | 10 | 57.6 | 0.0028 * |
| ladder_Independence | 10 | 1401 | 9.6 | 60.2 | 0.003 * |
| adapter_SampleMarginals | 10 | 1409 | 9.7 | 68.4 | 0.0016 * |
| ladder_FlowDependence | 10 | 1444 | 11 | 104 | 0.003 * |
| adapter_DensityEnsemble | 10 | 1446 | 9.6 | 105 | 0.00045 * |
| adapter_GaussianMarginals | 10 | 1449 | 13 | 109 | 0.00044 * |
| tr_JointRegressor_auto | 10 | 1529 | 14 | 189 | 2.5e-05 * |
| adapter_MixtureMarginals | 10 | 1532 | 20 | 192 | 0.001 * |
| ladder_MixtureDependence | 10 | 1575 | 20 | 234 | 0.0015 * |
| tr_JointRegressor_energy | 10 | 1575 | 14 | 235 | 3.2e-05 * |
| ladder_AffineGaussianCopula | 10 | 1610 | 23 | 269 | 0.0015 * |
| tr_JointRegressor_flow | 10 | 1672 | 26 | 331 | 0.00037 * |
| ladder_ConditionalGaussianCopula | 10 | 1724 | 32 | 383 | 0.0014 * |
| tr_JointRegressor_sklar | 10 | 1795 | 26 | 455 | 6.2e-06 * |
| ladder_AffineIndependence | 10 | 1796 | 35 | 455 | 0.00084 * |
| adapter_CopulaSpline | 10 | 1988 | 28 | 648 | 3.9e-06 * |
| tr_JointRegressor_mixture | 10 | 2047 | 31 | 706 | 1.2e-06 * |
| tr_JointRegressor_gaussian | 10 | 2371 | 21 | 1.03e+03 | 1.4e-08 * |
| torch_MVN_MLP | 10 | 2461 | 13 | 1.12e+03 | 7.6e-11 * |
| baseline_UnconditionalGaussian | 10 | 4129 | 24 | 2.79e+03 | 9.4e-12 * |
| ngboost_MVN | 10 | 9.043e+04 | 8.6e+04 | 8.91e+04 | 0.57 |

## CRPS

10 datasets (joint_gauss_xcorr, joint_heavy_tail, joint_missing, joint_nongauss, joint_nuisance_d32, joint_nuisance_d8, mt_enb, mt_jura, mt_rf1, mt_scm20d), 23 methods; Friedman chi2 = 101.4 (p = 3.6e-12), Iman-Davenport F = 7.701 (p = 5.5e-17), Nemenyi CD = 11.
Not on every dataset, so not ranked: ngboost_MVN, tr_JointRegressor_cv5.

| Method | Mean rank | Best on | Not worse on | Wilcoxon-Holm p vs top |
|:--|--:|--:|--:|--:|
| tr_JointRegressor_auto | 3.10 | 4 | 9 / 10 | - |
| adapter_DensityEnsemble | 3.20 | 3 | 7 / 10 | 0.97 |
| engression | 6.60 | 2 | 3 / 10 | 0.97 |
| adapter_BinnedMarginals | 7.50 | 0 | 2 / 10 | 0.97 |
| tr_JointRegressor_energy | 8.40 | 0 | 3 / 10 | 0.97 |
| ladder_GaussianCopula | 8.60 | 0 | 2 / 10 | 0.97 |
| ladder_Independence | 9.40 | 0 | 2 / 10 | 0.97 |
| ladder_SchaakeShuffle | 9.80 | 0 | 2 / 10 | 0.97 |
| adapter_GaussianMarginals | 10.00 | 0 | 2 / 10 | 0.97 |
| tr_JointRegressor_flow | 11.40 | 0 | 3 / 10 | 0.043 |
| adapter_CopulaSpline | 12.70 | 0 | 3 / 10 | 0.062 |
| ladder_AffineGaussianCopula | 13.10 | 0 | 2 / 10 | 0.97 |
| ladder_AffineIndependence | 13.40 | 0 | 2 / 10 | 0.97 |
| ladder_ConditionalGaussianCopula | 13.80 | 0 | 2 / 10 | 0.97 |
| tr_JointRegressor_mixture | 14.00 | 0 | 3 / 10 | 0.043 |
| ladder_MixtureDependence | 14.30 | 0 | 2 / 10 | 0.97 |
| adapter_MixtureMarginals | 14.40 | 0 | 3 / 10 | 0.97 |
| ladder_FlowDependence | 14.70 | 0 | 2 / 10 | 0.97 |
| adapter_SampleMarginals | 15.30 | 0 | 2 / 10 | 0.97 |
| torch_MVN_MLP | 16.40 | 0 | 4 / 10 | 0.043 |
| tr_JointRegressor_sklar | 16.40 | 0 | 3 / 10 | 0.043 |
| tr_JointRegressor_gaussian | 16.50 | 0 | 2 / 10 | 0.043 |
| baseline_UnconditionalGaussian | 23.00 | 0 | 0 / 10 | 0.043 |

### CRPS on joint_gauss_xcorr (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 0.2028 | 0.0011 | 0 | - |
| adapter_DensityEnsemble | 10 | 0.2032 | 0.0014 | 0.00043 | 0.34 |
| engression | 10 | 0.2043 | 0.0015 | 0.00146 | 0.027 * |
| torch_MVN_MLP | 10 | 0.205 | 0.0014 | 0.00216 | 0.0002 * |
| tr_JointRegressor_gaussian | 10 | 0.2055 | 0.0012 | 0.0027 | 1e-05 * |
| tr_JointRegressor_energy | 10 | 0.2062 | 0.0015 | 0.00343 | 2.8e-05 * |
| adapter_GaussianMarginals | 10 | 0.2065 | 0.0014 | 0.00368 | 1.2e-05 * |
| adapter_BinnedMarginals | 10 | 0.2069 | 0.0014 | 0.00406 | 5.6e-06 * |
| ladder_GaussianCopula | 10 | 0.2069 | 0.0014 | 0.00414 | 5.4e-06 * |
| ladder_Independence | 10 | 0.207 | 0.0014 | 0.00418 | 5.6e-06 * |
| ladder_SchaakeShuffle | 10 | 0.207 | 0.0014 | 0.00418 | 5.6e-06 * |
| ladder_ConditionalGaussianCopula | 10 | 0.2073 | 0.0014 | 0.00446 | 3.9e-06 * |
| adapter_CopulaSpline | 10 | 0.2073 | 0.0013 | 0.00449 | 9.7e-07 * |
| adapter_MixtureMarginals | 10 | 0.2073 | 0.0011 | 0.00451 | 1.9e-07 * |
| ladder_AffineGaussianCopula | 10 | 0.2076 | 0.0014 | 0.00474 | 3e-06 * |
| ladder_AffineIndependence | 10 | 0.2076 | 0.0014 | 0.00478 | 3.7e-06 * |
| ladder_MixtureDependence | 10 | 0.208 | 0.0015 | 0.00517 | 7.7e-06 * |
| ladder_FlowDependence | 10 | 0.2081 | 0.0014 | 0.00526 | 5.6e-06 * |
| tr_JointRegressor_flow | 10 | 0.2082 | 0.0014 | 0.00536 | 0.0002 * |
| adapter_SampleMarginals | 10 | 0.2082 | 0.0014 | 0.00539 | 3.6e-07 * |
| tr_JointRegressor_mixture | 10 | 0.2086 | 0.0012 | 0.00583 | 1.1e-06 * |
| tr_JointRegressor_sklar | 10 | 0.21 | 0.0014 | 0.00721 | 9.7e-07 * |
| ngboost_MVN | 10 | 0.2575 | 0.0013 | 0.0546 | 3.2e-12 * |
| baseline_UnconditionalGaussian | 10 | 0.5905 | 0.0019 | 0.388 | 3.4e-17 * |

### CRPS on joint_heavy_tail (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **engression** | 10 | 0.3516 | 0.0034 | 0 | - |
| tr_JointRegressor_auto | 10 | 0.3521 | 0.0034 | 0.00047 | 0.55 |
| adapter_DensityEnsemble | 10 | 0.3523 | 0.0032 | 0.000714 | 0.55 |
| tr_JointRegressor_energy | 10 | 0.3559 | 0.0039 | 0.00432 | 0.0011 * |
| adapter_BinnedMarginals | 10 | 0.3563 | 0.0035 | 0.00471 | 4.7e-05 * |
| ladder_SchaakeShuffle | 10 | 0.3563 | 0.0034 | 0.00472 | 4.7e-05 * |
| ladder_GaussianCopula | 10 | 0.3564 | 0.0035 | 0.00477 | 4.7e-05 * |
| ladder_Independence | 10 | 0.3564 | 0.0035 | 0.00484 | 4.7e-05 * |
| adapter_GaussianMarginals | 10 | 0.3567 | 0.0036 | 0.00506 | 4.6e-05 * |
| ladder_MixtureDependence | 10 | 0.3572 | 0.0034 | 0.00559 | 4.7e-05 * |
| ladder_AffineGaussianCopula | 10 | 0.3574 | 0.0034 | 0.0058 | 3.3e-05 * |
| ladder_AffineIndependence | 10 | 0.3575 | 0.0034 | 0.00588 | 3.2e-05 * |
| ladder_ConditionalGaussianCopula | 10 | 0.3575 | 0.0035 | 0.00591 | 4.3e-05 * |
| ladder_FlowDependence | 10 | 0.3575 | 0.0035 | 0.00594 | 7.9e-05 * |
| adapter_SampleMarginals | 10 | 0.3582 | 0.0034 | 0.00662 | 2.1e-05 * |
| tr_JointRegressor_flow | 10 | 0.3594 | 0.0031 | 0.00785 | 7e-05 * |
| adapter_MixtureMarginals | 10 | 0.3598 | 0.0036 | 0.00823 | 1.7e-06 * |
| adapter_CopulaSpline | 10 | 0.3607 | 0.0039 | 0.00907 | 2.9e-05 * |
| tr_JointRegressor_sklar | 10 | 0.3614 | 0.0035 | 0.0098 | 5.3e-05 * |
| tr_JointRegressor_mixture | 10 | 0.3654 | 0.0034 | 0.0138 | 1.3e-07 * |
| tr_JointRegressor_gaussian | 10 | 0.3823 | 0.011 | 0.0307 | 0.038 * |
| torch_MVN_MLP | 10 | 0.3897 | 0.015 | 0.0381 | 0.069 |
| ngboost_MVN | 10 | 0.4391 | 0.0033 | 0.0875 | 5.5e-10 * |
| baseline_UnconditionalGaussian | 10 | 0.7206 | 0.0037 | 0.369 | 4.9e-15 * |

### CRPS on joint_missing (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 0.2053 | 0.0012 | 0 | - |
| adapter_DensityEnsemble | 10 | 0.2071 | 0.0012 | 0.00175 | 0.0063 * |
| engression | 10 | 0.2075 | 0.0011 | 0.00218 | 0.006 * |
| tr_JointRegressor_energy | 10 | 0.2077 | 0.0012 | 0.00236 | 0.0012 * |
| tr_JointRegressor_gaussian | 10 | 0.2079 | 0.0011 | 0.00256 | 0.0012 * |
| adapter_CopulaSpline | 10 | 0.2093 | 0.0014 | 0.00398 | 0.0011 * |
| tr_JointRegressor_mixture | 10 | 0.2109 | 0.0011 | 0.00553 | 2e-06 * |
| tr_JointRegressor_sklar | 10 | 0.2126 | 0.0011 | 0.00725 | 5.2e-07 * |
| tr_JointRegressor_flow | 10 | 0.2144 | 0.0014 | 0.00906 | 3.6e-05 * |
| torch_MVN_MLP | 10 | 0.2145 | 0.0015 | 0.00913 | 0.00096 * |
| adapter_GaussianMarginals | 10 | 0.215 | 0.0013 | 0.00969 | 1e-06 * |
| adapter_BinnedMarginals | 10 | 0.2153 | 0.0012 | 0.00998 | 3.5e-07 * |
| ladder_GaussianCopula | 10 | 0.2154 | 0.0012 | 0.0101 | 3.4e-07 * |
| ladder_Independence | 10 | 0.2155 | 0.0012 | 0.0101 | 3.1e-07 * |
| ladder_SchaakeShuffle | 10 | 0.2155 | 0.0012 | 0.0102 | 1.3e-07 * |
| ladder_AffineGaussianCopula | 10 | 0.216 | 0.0012 | 0.0106 | 2.7e-07 * |
| ladder_AffineIndependence | 10 | 0.216 | 0.0012 | 0.0106 | 2.5e-07 * |
| ladder_MixtureDependence | 10 | 0.2162 | 0.0013 | 0.0108 | 6.5e-07 * |
| ladder_FlowDependence | 10 | 0.2162 | 0.0013 | 0.0108 | 4.2e-07 * |
| ladder_ConditionalGaussianCopula | 10 | 0.2164 | 0.0012 | 0.0111 | 8.3e-08 * |
| adapter_SampleMarginals | 10 | 0.2169 | 0.0013 | 0.0115 | 1.1e-07 * |
| adapter_MixtureMarginals | 10 | 0.218 | 0.0012 | 0.0126 | 1.8e-06 * |
| ngboost_MVN | 10 | 0.2623 | 0.0013 | 0.0569 | 5.3e-12 * |
| baseline_UnconditionalGaussian | 10 | 0.591 | 0.0021 | 0.386 | 1.2e-17 * |

### CRPS on joint_nongauss (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **adapter_DensityEnsemble** | 10 | 412.2 | 2.1 | 0 | - |
| tr_JointRegressor_auto | 10 | 413.5 | 2.1 | 1.3 | 0.054 |
| engression | 10 | 414.3 | 2.4 | 2.12 | 0.028 * |
| tr_JointRegressor_energy | 10 | 418.1 | 2.1 | 5.82 | 0.00021 * |
| adapter_BinnedMarginals | 10 | 418.5 | 2.2 | 6.3 | 7.4e-05 * |
| ladder_GaussianCopula | 10 | 418.6 | 2.2 | 6.36 | 7.4e-05 * |
| ladder_Independence | 10 | 418.6 | 2.2 | 6.37 | 7.4e-05 * |
| ladder_ConditionalGaussianCopula | 10 | 418.6 | 2.2 | 6.41 | 7.3e-05 * |
| ladder_SchaakeShuffle | 10 | 418.7 | 2.2 | 6.43 | 0.00013 * |
| adapter_MixtureMarginals | 10 | 418.8 | 2.3 | 6.59 | 7.4e-05 * |
| ladder_AffineGaussianCopula | 10 | 418.8 | 2.2 | 6.62 | 5.5e-05 * |
| ladder_AffineIndependence | 10 | 418.9 | 2.2 | 6.63 | 5.5e-05 * |
| ladder_MixtureDependence | 10 | 419 | 2.2 | 6.79 | 0.00011 * |
| ladder_FlowDependence | 10 | 419.7 | 2.3 | 7.42 | 7.3e-05 * |
| tr_JointRegressor_mixture | 10 | 419.7 | 2.2 | 7.47 | 3.9e-05 * |
| adapter_SampleMarginals | 10 | 420.5 | 2.2 | 8.22 | 5.9e-06 * |
| tr_JointRegressor_flow | 10 | 420.7 | 2.3 | 8.48 | 1.2e-05 * |
| adapter_GaussianMarginals | 10 | 421.3 | 2.2 | 9.06 | 2.9e-06 * |
| adapter_CopulaSpline | 10 | 421.9 | 3 | 9.71 | 0.00013 * |
| torch_MVN_MLP | 10 | 422.2 | 2.4 | 10 | 4.2e-07 * |
| tr_JointRegressor_sklar | 10 | 422.4 | 2.1 | 10.2 | 3.1e-07 * |
| tr_JointRegressor_gaussian | 10 | 423.1 | 2.5 | 10.8 | 5.5e-05 * |
| ngboost_MVN | 10 | 436.9 | 2.5 | 24.6 | 2.4e-09 * |
| baseline_UnconditionalGaussian | 10 | 597.3 | 2.3 | 185 | 1.2e-14 * |

### CRPS on joint_nuisance_d32 (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **adapter_DensityEnsemble** | 10 | 0.3572 | 0.0016 | 0 | - |
| tr_JointRegressor_auto | 10 | 0.3573 | 0.0015 | 8.03e-05 | 0.87 |
| tr_JointRegressor_flow | 10 | 0.3622 | 0.0018 | 0.00502 | 3.1e-05 * |
| engression | 10 | 0.3625 | 0.0014 | 0.00531 | 0.00072 * |
| tr_JointRegressor_energy | 10 | 0.3625 | 0.0013 | 0.00533 | 0.00072 * |
| tr_JointRegressor_mixture | 10 | 0.3646 | 0.0015 | 0.0074 | 5.9e-05 * |
| ladder_SchaakeShuffle | 10 | 0.3647 | 0.0017 | 0.00749 | 5.9e-05 * |
| adapter_GaussianMarginals | 10 | 0.3647 | 0.0016 | 0.00757 | 1.8e-05 * |
| adapter_BinnedMarginals | 10 | 0.365 | 0.0016 | 0.00784 | 1.4e-05 * |
| ladder_Independence | 10 | 0.3651 | 0.0017 | 0.00788 | 2.1e-05 * |
| ladder_GaussianCopula | 10 | 0.3651 | 0.0016 | 0.00795 | 1.3e-05 * |
| ladder_AffineIndependence | 10 | 0.3653 | 0.0017 | 0.00809 | 2.3e-05 * |
| ladder_ConditionalGaussianCopula | 10 | 0.3653 | 0.0016 | 0.00809 | 1.1e-05 * |
| ladder_AffineGaussianCopula | 10 | 0.3653 | 0.0017 | 0.00817 | 1.8e-05 * |
| ladder_MixtureDependence | 10 | 0.3654 | 0.0017 | 0.00818 | 4.3e-05 * |
| ladder_FlowDependence | 10 | 0.3662 | 0.0017 | 0.00898 | 1.8e-05 * |
| adapter_MixtureMarginals | 10 | 0.3668 | 0.0015 | 0.0096 | 3.9e-06 * |
| adapter_SampleMarginals | 10 | 0.3676 | 0.0016 | 0.0104 | 1.8e-06 * |
| tr_JointRegressor_sklar | 10 | 0.3689 | 0.0018 | 0.0118 | 9.6e-06 * |
| adapter_CopulaSpline | 10 | 0.3793 | 0.0027 | 0.0221 | 4.2e-06 * |
| torch_MVN_MLP | 10 | 0.4191 | 0.0051 | 0.0619 | 1.1e-05 * |
| tr_JointRegressor_gaussian | 10 | 0.504 | 0.0051 | 0.147 | 7.7e-09 * |
| baseline_UnconditionalGaussian | 10 | 0.7287 | 0.0014 | 0.372 | 2.8e-18 * |

### CRPS on joint_nuisance_d8 (independent splits)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 0.4062 | 0.0017 | 0 | - |
| torch_MVN_MLP | 10 | 0.408 | 0.0013 | 0.00178 | 0.095 |
| adapter_DensityEnsemble | 10 | 0.4084 | 0.0015 | 0.0022 | 0.0079 * |
| adapter_CopulaSpline | 10 | 0.4086 | 0.0018 | 0.00239 | 0.0045 * |
| tr_JointRegressor_gaussian | 10 | 0.4104 | 0.0018 | 0.00419 | 0.0029 * |
| engression | 10 | 0.4134 | 0.0016 | 0.00712 | 1.1e-05 * |
| tr_JointRegressor_flow | 10 | 0.4139 | 0.0014 | 0.00761 | 0.00012 * |
| tr_JointRegressor_mixture | 10 | 0.4144 | 0.0018 | 0.00813 | 5.1e-06 * |
| tr_JointRegressor_energy | 10 | 0.4156 | 0.0019 | 0.00932 | 8.3e-06 * |
| adapter_GaussianMarginals | 10 | 0.4177 | 0.0023 | 0.0115 | 8.1e-06 * |
| adapter_BinnedMarginals | 10 | 0.4181 | 0.0022 | 0.0119 | 4.2e-06 * |
| ladder_Independence | 10 | 0.4182 | 0.0022 | 0.012 | 4e-06 * |
| ladder_GaussianCopula | 10 | 0.4183 | 0.0022 | 0.012 | 4.2e-06 * |
| ladder_ConditionalGaussianCopula | 10 | 0.4183 | 0.0022 | 0.012 | 4e-06 * |
| ladder_SchaakeShuffle | 10 | 0.4184 | 0.0023 | 0.0122 | 8.3e-06 * |
| ladder_AffineIndependence | 10 | 0.4187 | 0.0022 | 0.0124 | 2.9e-06 * |
| ladder_AffineGaussianCopula | 10 | 0.4187 | 0.0022 | 0.0125 | 3e-06 * |
| ladder_MixtureDependence | 10 | 0.4193 | 0.0022 | 0.013 | 2.3e-06 * |
| adapter_MixtureMarginals | 10 | 0.4194 | 0.0018 | 0.0131 | 7e-09 * |
| adapter_SampleMarginals | 10 | 0.4206 | 0.0021 | 0.0144 | 8.3e-07 * |
| ladder_FlowDependence | 10 | 0.421 | 0.0019 | 0.0147 | 1.2e-07 * |
| tr_JointRegressor_sklar | 10 | 0.4222 | 0.0021 | 0.0159 | 2.3e-06 * |
| ngboost_MVN | 10 | 0.5198 | 0.0017 | 0.114 | 8e-14 * |
| baseline_UnconditionalGaussian | 10 | 0.8279 | 0.0017 | 0.422 | 1.4e-16 * |

### CRPS on mt_enb (resampled splits, n_test/n_train = 0.38)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **adapter_DensityEnsemble** | 10 | 0.5185 | 0.014 | 0 | - |
| adapter_CopulaSpline | 10 | 0.5499 | 0.017 | 0.0314 | 1 |
| tr_JointRegressor_auto | 10 | 0.5505 | 0.021 | 0.032 | 1 |
| adapter_BinnedMarginals | 10 | 0.5722 | 0.022 | 0.0537 | 1 |
| ladder_GaussianCopula | 10 | 0.5727 | 0.022 | 0.0542 | 1 |
| ladder_Independence | 10 | 0.573 | 0.022 | 0.0545 | 1 |
| ladder_SchaakeShuffle | 10 | 0.573 | 0.022 | 0.0545 | 1 |
| tr_JointRegressor_cv5 | 10 | 0.5746 | 0.026 | 0.0561 | 1 |
| adapter_SampleMarginals | 10 | 0.5781 | 0.022 | 0.0596 | 1 |
| ladder_FlowDependence | 10 | 0.5839 | 0.023 | 0.0654 | 1 |
| ladder_AffineGaussianCopula | 10 | 0.5853 | 0.024 | 0.0668 | 1 |
| ladder_AffineIndependence | 10 | 0.5854 | 0.025 | 0.0669 | 1 |
| ladder_MixtureDependence | 10 | 0.5885 | 0.023 | 0.07 | 1 |
| adapter_GaussianMarginals | 10 | 0.5906 | 0.023 | 0.0721 | 1 |
| ladder_ConditionalGaussianCopula | 10 | 0.592 | 0.021 | 0.0735 | 1 |
| tr_JointRegressor_flow | 10 | 0.614 | 0.051 | 0.0955 | 1 |
| adapter_MixtureMarginals | 10 | 0.692 | 0.043 | 0.173 | 1 |
| ngboost_MVN | 10 | 0.7517 | 0.02 | 0.233 | 0.003 * |
| tr_JointRegressor_energy | 10 | 0.8661 | 0.13 | 0.348 | 1 |
| tr_JointRegressor_sklar | 10 | 0.9036 | 0.064 | 0.385 | 0.29 |
| tr_JointRegressor_mixture | 10 | 0.9784 | 0.086 | 0.46 | 0.46 |
| engression | 10 | 1.085 | 0.029 | 0.566 | 1e-05 * |
| torch_MVN_MLP | 10 | 1.279 | 0.031 | 0.76 | 2.3e-06 * |
| tr_JointRegressor_gaussian | 10 | 1.329 | 0.037 | 0.811 | 7e-06 * |
| baseline_UnconditionalGaussian | 10 | 5.756 | 0.045 | 5.24 | 4.3e-11 * |

### CRPS on mt_jura (resampled splits, n_test/n_train = 0.37)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_cv5** | 10 | 2.068 | 0.13 | 0 | - |
| adapter_DensityEnsemble | 10 | 2.073 | 0.12 | 0.00523 | 1 |
| tr_JointRegressor_auto | 10 | 2.112 | 0.14 | 0.0444 | 1 |
| adapter_MixtureMarginals | 10 | 2.198 | 0.11 | 0.13 | 1 |
| adapter_CopulaSpline | 10 | 2.222 | 0.14 | 0.154 | 1 |
| tr_JointRegressor_flow | 10 | 2.242 | 0.14 | 0.174 | 1 |
| tr_JointRegressor_mixture | 10 | 2.258 | 0.14 | 0.19 | 1 |
| engression | 10 | 2.275 | 0.14 | 0.207 | 1 |
| adapter_GaussianMarginals | 10 | 2.278 | 0.2 | 0.21 | 1 |
| ladder_GaussianCopula | 10 | 2.299 | 0.17 | 0.231 | 1 |
| adapter_BinnedMarginals | 10 | 2.299 | 0.17 | 0.231 | 1 |
| ladder_SchaakeShuffle | 10 | 2.3 | 0.18 | 0.232 | 1 |
| ladder_Independence | 10 | 2.301 | 0.17 | 0.233 | 1 |
| adapter_SampleMarginals | 10 | 2.305 | 0.16 | 0.237 | 1 |
| ladder_AffineGaussianCopula | 10 | 2.312 | 0.16 | 0.244 | 1 |
| ladder_AffineIndependence | 10 | 2.314 | 0.16 | 0.246 | 1 |
| tr_JointRegressor_sklar | 10 | 2.335 | 0.18 | 0.267 | 1 |
| tr_JointRegressor_energy | 10 | 2.343 | 0.12 | 0.275 | 0.5 |
| ladder_ConditionalGaussianCopula | 10 | 2.383 | 0.17 | 0.315 | 1 |
| ladder_FlowDependence | 10 | 2.396 | 0.25 | 0.328 | 1 |
| torch_MVN_MLP | 10 | 2.405 | 0.13 | 0.337 | 1 |
| ladder_MixtureDependence | 10 | 2.408 | 0.17 | 0.34 | 1 |
| tr_JointRegressor_gaussian | 10 | 2.445 | 0.2 | 0.377 | 1 |
| ngboost_MVN | 10 | 2.46 | 0.14 | 0.392 | 1 |
| baseline_UnconditionalGaussian | 10 | 4.436 | 0.18 | 2.37 | 1.2e-05 * |

### CRPS on mt_rf1 (resampled splits, n_test/n_train = 0.21)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **tr_JointRegressor_auto** | 10 | 0.7369 | 0.03 | 0 | - |
| tr_JointRegressor_sklar | 10 | 0.7948 | 0.047 | 0.0579 | 0.86 |
| adapter_DensityEnsemble | 10 | 0.8461 | 0.041 | 0.109 | 0.86 |
| tr_JointRegressor_energy | 10 | 0.8759 | 0.0085 | 0.139 | 0.4 |
| tr_JointRegressor_flow | 10 | 0.9932 | 0.047 | 0.256 | 0.12 |
| adapter_GaussianMarginals | 10 | 1.061 | 0.046 | 0.324 | 0.024 * |
| adapter_BinnedMarginals | 10 | 1.071 | 0.047 | 0.334 | 0.024 * |
| ladder_GaussianCopula | 10 | 1.072 | 0.047 | 0.335 | 0.024 * |
| ladder_Independence | 10 | 1.072 | 0.047 | 0.335 | 0.024 * |
| ladder_SchaakeShuffle | 10 | 1.073 | 0.047 | 0.336 | 0.024 * |
| ladder_AffineGaussianCopula | 10 | 1.076 | 0.047 | 0.339 | 0.024 * |
| ladder_AffineIndependence | 10 | 1.076 | 0.047 | 0.339 | 0.024 * |
| ladder_ConditionalGaussianCopula | 10 | 1.082 | 0.048 | 0.345 | 0.022 * |
| adapter_SampleMarginals | 10 | 1.086 | 0.047 | 0.349 | 0.022 * |
| ladder_FlowDependence | 10 | 1.096 | 0.048 | 0.359 | 0.022 * |
| ladder_MixtureDependence | 10 | 1.1 | 0.048 | 0.363 | 0.022 * |
| adapter_MixtureMarginals | 10 | 1.192 | 0.32 | 0.455 | 0.86 |
| engression | 10 | 1.217 | 0.037 | 0.48 | 0.00077 * |
| tr_JointRegressor_mixture | 10 | 1.376 | 0.26 | 0.639 | 0.86 |
| tr_JointRegressor_gaussian | 10 | 3.112 | 1.2 | 2.37 | 0.86 |
| adapter_CopulaSpline | 7 | 3.398 | 0.4 | 2.66 | 0.058 |
| torch_MVN_MLP | 6 | 4.896 | 0.86 | 4.16 | 0.18 |
| baseline_UnconditionalGaussian | 10 | 16.23 | 0.065 | 15.5 | 1.1e-14 * |
| ngboost_MVN | 10 | 3588 | 1.5e+03 | 3.59e+03 | 0.86 |

### CRPS on mt_scm20d (resampled splits, n_test/n_train = 0.21)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **engression** | 10 | 45.81 | 0.36 | 0 | - |
| ladder_FlowDependence | 10 | 49.27 | 0.37 | 3.47 | 0.001 * |
| ladder_MixtureDependence | 10 | 49.32 | 0.36 | 3.51 | 0.001 * |
| adapter_BinnedMarginals | 10 | 49.32 | 0.4 | 3.52 | 0.001 * |
| ladder_GaussianCopula | 10 | 49.33 | 0.4 | 3.52 | 0.001 * |
| ladder_Independence | 10 | 49.33 | 0.41 | 3.52 | 0.001 * |
| ladder_SchaakeShuffle | 10 | 49.33 | 0.4 | 3.52 | 0.001 * |
| adapter_SampleMarginals | 10 | 49.42 | 0.4 | 3.61 | 0.001 * |
| adapter_MixtureMarginals | 10 | 49.59 | 0.63 | 3.78 | 0.017 * |
| adapter_GaussianMarginals | 10 | 49.72 | 0.44 | 3.92 | 0.001 * |
| ladder_AffineIndependence | 10 | 50.1 | 0.38 | 4.29 | 0.001 * |
| ladder_AffineGaussianCopula | 10 | 50.11 | 0.38 | 4.3 | 0.001 * |
| ladder_ConditionalGaussianCopula | 10 | 51.2 | 0.4 | 5.39 | 0.00081 * |
| tr_JointRegressor_energy | 10 | 53.12 | 0.51 | 7.31 | 0.00063 * |
| adapter_DensityEnsemble | 10 | 53.83 | 0.32 | 8.02 | 1.7e-05 * |
| tr_JointRegressor_auto | 10 | 55.98 | 0.3 | 10.2 | 2.7e-06 * |
| tr_JointRegressor_sklar | 10 | 56.78 | 0.69 | 11 | 3.8e-05 * |
| tr_JointRegressor_flow | 10 | 61.24 | 0.75 | 15.4 | 4.3e-05 * |
| tr_JointRegressor_mixture | 10 | 72.7 | 1 | 26.9 | 2.7e-07 * |
| adapter_CopulaSpline | 10 | 73.1 | 0.91 | 27.3 | 3.5e-07 * |
| tr_JointRegressor_gaussian | 10 | 87.29 | 0.59 | 41.5 | 1.3e-09 * |
| torch_MVN_MLP | 10 | 89.9 | 0.48 | 44.1 | 1.6e-10 * |
| baseline_UnconditionalGaussian | 10 | 150.1 | 0.55 | 104 | 2.7e-13 * |
| ngboost_MVN | 10 | 258.2 | 1.5e+02 | 212 | 0.43 |

`*`: significantly worse than the best method on that dataset.

| Suite | Data set | Method | Splits | NLL | ES | VS | CRPS |
|:--|:--|:--|--:|--:|--:|--:|--:|
| density_parity | california_housing | torchregress_JointRegressor | 5 | identical | identical | - | identical |
| density_parity | energy_efficiency | torchregress_JointRegressor | 5 | identical | identical | identical | identical |
| density_parity | mt_enb | torchregress_JointRegressor | 10 | -0.00377 ± 0.0054 (p 0.5) | -0.000136 ± 0.0003 (p 0.66) | +9.13e-05 ± 0.00012 (p 0.47) | -6.29e-05 ± 0.00015 (p 0.69) |
| density_parity | mt_jura | torchregress_JointRegressor | 5 | identical | identical | identical | identical |
| density_parity | mt_rf1 | torchregress_JointRegressor | 10 | identical | identical | identical | identical |
| density_parity | mt_scm20d | torchregress_JointRegressor | 5 | identical | identical | identical | identical |
| joint_regression | joint_gauss_xcorr | tr_JointRegressor_auto | 5 | +9.44e-05 ± 0.00017 (p 0.61) | +0.000235 ± 0.00041 (p 0.59) | +5.07e-05 ± 0.00052 (p 0.93) | +8.6e-05 ± 0.00019 (p 0.67) |
| joint_regression | joint_gauss_xcorr | tr_JointRegressor_sklar | 5 | -0.0878 ± 0.0072 (p 0.00026) * | -0.00199 ± 0.00087 (p 0.084) | -0.0014 ± 0.0011 (p 0.28) | -0.0014 ± 0.00041 (p 0.028) * |
| joint_regression | joint_heavy_tail | tr_JointRegressor_auto | 5 | identical | identical | identical | identical |
| joint_regression | joint_heavy_tail | tr_JointRegressor_sklar | 5 | identical | identical | identical | identical |
| joint_regression | joint_missing | tr_JointRegressor_auto | 10 | identical | identical | identical | identical |
| joint_regression | joint_missing | tr_JointRegressor_sklar | 10 | -0.0933 ± 0.028 (p 0.0085) * | -0.00345 ± 0.001 (p 0.0075) * | -0.000791 ± 0.00089 (p 0.4) | -0.0019 ± 0.00042 (p 0.0015) * |
| joint_regression | joint_nongauss | tr_JointRegressor_auto | 10 | identical | identical | identical | identical |
| joint_regression | joint_nongauss | tr_JointRegressor_sklar | 10 | identical | identical | identical | identical |
| joint_regression | joint_nuisance_d32 | tr_JointRegressor_auto | 10 | -0.169 ± 0.02 (p 1.6e-05) * | -0.00135 ± 0.0022 (p 0.55) | -0.025 ± 0.063 (p 0.7) | -0.000237 ± 0.00028 (p 0.42) |
| joint_regression | joint_nuisance_d32 | tr_JointRegressor_sklar | 10 | -5.84 ± 0.65 (p 8.5e-06) * | -0.0385 ± 0.0058 (p 9.4e-05) * | -1 ± 0.18 (p 0.00043) * | -0.00589 ± 0.00089 (p 9.7e-05) * |
| joint_regression | joint_nuisance_d8 | tr_JointRegressor_auto | 5 | -0.000151 ± 0.0001 (p 0.22) | -0.000332 ± 0.00027 (p 0.28) | -0.00183 ± 0.0024 (p 0.5) | -0.000125 ± 8.5e-05 (p 0.22) |
| joint_regression | joint_nuisance_d8 | tr_JointRegressor_sklar | 5 | -0.89 ± 0.17 (p 0.0069) * | -0.0172 ± 0.0047 (p 0.022) * | -0.0602 ± 0.016 (p 0.018) * | -0.00548 ± 0.0012 (p 0.011) * |
| joint_regression | mt_enb | tr_JointRegressor_auto | 5 | identical | identical | identical | identical |
| joint_regression | mt_enb | tr_JointRegressor_cv5 | 5 | identical | identical | identical | identical |
| joint_regression | mt_enb | tr_JointRegressor_sklar | 5 | identical | identical | identical | identical |
| joint_regression | mt_jura | tr_JointRegressor_auto | 5 | identical | identical | identical | identical |
| joint_regression | mt_jura | tr_JointRegressor_cv5 | 5 | +0.000332 ± 0.00056 (p 0.59) | +0.0239 ± 0.04 (p 0.59) | +0.0133 ± 0.022 (p 0.59) | +0.00787 ± 0.013 (p 0.59) |
| joint_regression | mt_jura | tr_JointRegressor_sklar | 5 | -0.1 ± 0.17 (p 0.59) | -0.0339 ± 0.057 (p 0.59) | -0.0757 ± 0.13 (p 0.59) | -0.0129 ± 0.022 (p 0.59) |
| joint_regression | mt_rf1 | tr_JointRegressor_auto | 10 | identical | identical | identical | identical |
| joint_regression | mt_rf1 | tr_JointRegressor_sklar | 10 | identical | identical | identical | identical |
| joint_regression | mt_scm20d | tr_JointRegressor_auto | 8 | identical | identical | identical | identical |
| joint_regression | mt_scm20d | tr_JointRegressor_sklar | 8 | identical | identical | identical | identical |

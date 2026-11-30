| Suite | Data set | Method | Splits | NLL | ES | VS | CRPS |
|:--|:--|:--|--:|--:|--:|--:|--:|
| density_parity | california_housing | torchregress_JointRegressor | 5 | -0.00071 ± 0.0011 (p 0.54) | -0.000246 ± 0.00078 (p 0.77) | - | -0.000246 ± 0.00078 (p 0.77) |
| density_parity | energy_efficiency | torchregress_JointRegressor | 5 | +0.000136 ± 0.0011 (p 0.91) | -0.000392 ± 0.00079 (p 0.65) | -3.77e-05 ± 9.3e-05 (p 0.71) | -0.00025 ± 0.0004 (p 0.57) |
| density_parity | mt_enb | torchregress_JointRegressor | 10 | +0.000883 ± 0.00021 (p 0.0022) * | +0.000319 ± 0.00044 (p 0.48) | -5.25e-05 ± 0.00012 (p 0.68) | +0.000186 ± 0.00025 (p 0.47) |
| density_parity | mt_jura | torchregress_JointRegressor | 5 | -0.00324 ± 0.0053 (p 0.58) | -0.00166 ± 0.0034 (p 0.65) | +0.000238 ± 0.0015 (p 0.88) | -0.000735 ± 0.0017 (p 0.69) |
| density_parity | mt_rf1 | torchregress_JointRegressor | 10 | +0.000994 ± 1.3e-05 (p 6.2e-14) * | -5.97e-06 ± 0.0002 (p 0.98) | +6.5e-05 ± 0.00045 (p 0.89) | +1.84e-06 ± 3.7e-05 (p 0.96) |
| density_parity | mt_scm20d | torchregress_JointRegressor | 5 | -0.00685 ± 0.0067 (p 0.37) | -0.0017 ± 0.00083 (p 0.11) | +0.00357 ± 0.0087 (p 0.7) | -0.000324 ± 0.00022 (p 0.22) |
| joint_regression | joint_gauss_xcorr | tr_JointRegressor_auto | 5 | +0.000973 ± 3.9e-06 (p 1.6e-09) * | +3.92e-05 ± 0.00032 (p 0.91) | +0.000146 ± 0.00049 (p 0.78) | +4.66e-05 ± 0.0002 (p 0.82) |
| joint_regression | joint_heavy_tail | tr_JointRegressor_auto | 5 | -0.0289 ± 0.009 (p 0.032) * | +0.000644 ± 0.00058 (p 0.33) | +0.00125 ± 0.001 (p 0.29) | +0.000113 ± 0.00028 (p 0.7) |
| joint_regression | joint_missing | tr_JointRegressor_auto | 10 | +0.000969 ± 8.4e-06 (p 1.4e-15) * | +0.000616 ± 0.00032 (p 0.083) | +0.000593 ± 0.00013 (p 0.0014) * | +0.000289 ± 0.00017 (p 0.13) |
| joint_regression | joint_nongauss | tr_JointRegressor_auto | 10 | -0.00134 ± 0.0012 (p 0.31) | +0.859 ± 0.41 (p 0.063) | +0.842 ± 0.68 (p 0.24) | +0.197 ± 0.16 (p 0.26) |
| joint_regression | joint_nuisance_d32 | tr_JointRegressor_auto | 10 | +0.001 ± 2.8e-09 (p 4.7e-47) * | -0.000441 ± 0.0016 (p 0.79) | -0.0558 ± 0.047 (p 0.26) | -1.61e-05 ± 0.0002 (p 0.94) |
| joint_regression | joint_nuisance_d8 | tr_JointRegressor_auto | 5 | +0.001 ± 4.6e-08 (p 2.7e-17) * | +0.000457 ± 0.0018 (p 0.81) | +0.00336 ± 0.0052 (p 0.55) | +6.08e-05 ± 0.00048 (p 0.9) |
| joint_regression | mt_enb | tr_JointRegressor_auto | 5 | +0.000887 ± 0.00016 (p 0.0048) * | -0.00767 ± 0.0045 (p 0.16) | -0.00102 ± 0.0024 (p 0.69) | -0.00465 ± 0.0026 (p 0.15) |
| joint_regression | mt_enb | tr_JointRegressor_cv5 | 5 | +0.000463 ± 0.0006 (p 0.48) | +0.00363 ± 0.0098 (p 0.73) | -0.00142 ± 0.003 (p 0.66) | +0.00206 ± 0.0055 (p 0.73) |
| joint_regression | mt_jura | tr_JointRegressor_auto | 5 | -0.000829 ± 0.0015 (p 0.6) | -0.0417 ± 0.062 (p 0.54) | -0.0376 ± 0.042 (p 0.42) | -0.0141 ± 0.023 (p 0.58) |
| joint_regression | mt_jura | tr_JointRegressor_cv5 | 5 | +0.0038 ± 0.0033 (p 0.31) | -0.111 ± 0.069 (p 0.18) | -0.0964 ± 0.076 (p 0.28) | -0.037 ± 0.022 (p 0.17) |
| joint_regression | mt_rf1 | tr_JointRegressor_auto | 10 | -1.54 ± 2.7 (p 0.58) | -0.00197 ± 0.0081 (p 0.81) | +0.00417 ± 0.012 (p 0.74) | -0.00071 ± 0.0016 (p 0.66) |
| joint_regression | mt_scm20d | tr_JointRegressor_auto | 8 | -0.0124 ± 0.0062 (p 0.087) | -0.204 ± 0.26 (p 0.45) | -1.25 ± 1.6 (p 0.46) | -0.0399 ± 0.062 (p 0.54) |

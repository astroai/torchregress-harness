| Suite | Data set | Method | Splits | NLL | ES | VS | CRPS |
|:--|:--|:--|--:|--:|--:|--:|--:|
| density_parity | california_housing | torchregress_JointRegressor | 10 | -7.2e-05 ± 0.00074 (p 0.92) | -0.000141 ± 0.0005 (p 0.78) | - | -0.000141 ± 0.0005 (p 0.78) |
| density_parity | energy_efficiency | torchregress_JointRegressor | 10 | +0.000536 ± 0.00069 (p 0.46) | -0.00017 ± 0.0007 (p 0.81) | +4.07e-05 ± 0.00014 (p 0.77) | -0.000103 ± 0.00038 (p 0.79) |
| density_parity | mt_enb | torchregress_JointRegressor | 10 | -0.00288 ± 0.0054 (p 0.61) | +0.000183 ± 0.00058 (p 0.76) | +3.88e-05 ± 0.00017 (p 0.83) | +0.000123 ± 0.00032 (p 0.71) |
| density_parity | mt_jura | torchregress_JointRegressor | 10 | -0.0309 ± 0.06 (p 0.62) | +0.000304 ± 0.0039 (p 0.94) | -0.000214 ± 0.0026 (p 0.94) | +0.000122 ± 0.0019 (p 0.95) |
| density_parity | mt_rf1 | torchregress_JointRegressor | 10 | +0.000994 ± 1.3e-05 (p 6.2e-14) * | -5.97e-06 ± 0.0002 (p 0.98) | +6.5e-05 ± 0.00045 (p 0.89) | +1.84e-06 ± 3.7e-05 (p 0.96) |
| density_parity | mt_scm20d | torchregress_JointRegressor | 10 | -0.00554 ± 0.0048 (p 0.28) | -0.000538 ± 0.0013 (p 0.68) | +0.00452 ± 0.0068 (p 0.52) | -0.000135 ± 0.00029 (p 0.65) |
| joint_regression | joint_gauss_xcorr | tr_JointRegressor_auto | 10 | +0.000345 ± 0.00069 (p 0.63) | +0.000626 ± 0.00025 (p 0.032) * | +0.000306 ± 0.00019 (p 0.15) | +0.000351 ± 0.00012 (p 0.019) * |
| joint_regression | joint_heavy_tail | tr_JointRegressor_auto | 10 | -0.0277 ± 0.0067 (p 0.0025) * | +0.000601 ± 0.00032 (p 0.093) | +0.00095 ± 0.00067 (p 0.19) | +0.000139 ± 0.00016 (p 0.4) |
| joint_regression | joint_missing | tr_JointRegressor_auto | 10 | +0.000969 ± 8.4e-06 (p 1.4e-15) * | +0.000616 ± 0.00032 (p 0.083) | +0.000593 ± 0.00013 (p 0.0014) * | +0.000289 ± 0.00017 (p 0.13) |
| joint_regression | joint_nongauss | tr_JointRegressor_auto | 10 | -0.00134 ± 0.0012 (p 0.31) | +0.859 ± 0.41 (p 0.063) | +0.842 ± 0.68 (p 0.24) | +0.197 ± 0.16 (p 0.26) |
| joint_regression | joint_nuisance_d32 | tr_JointRegressor_auto | 10 | -0.168 ± 0.02 (p 1.7e-05) * | -0.00179 ± 0.0022 (p 0.44) | -0.0808 ± 0.072 (p 0.29) | -0.000253 ± 0.00028 (p 0.4) |
| joint_regression | joint_nuisance_d8 | tr_JointRegressor_auto | 10 | +0.000925 ± 5.5e-05 (p 4e-08) * | +0.000752 ± 0.00086 (p 0.41) | +0.00428 ± 0.0031 (p 0.2) | +0.000158 ± 0.00024 (p 0.52) |
| joint_regression | mt_enb | tr_JointRegressor_auto | 10 | +0.000932 ± 0.0001 (p 7e-06) * | -0.00725 ± 0.0041 (p 0.11) | -0.00263 ± 0.0028 (p 0.37) | -0.00416 ± 0.0026 (p 0.14) |
| joint_regression | mt_enb | tr_JointRegressor_cv5 | 10 | -0.00372 ± 0.0058 (p 0.53) | +0.00324 ± 0.0067 (p 0.64) | -0.000836 ± 0.0027 (p 0.76) | +0.00203 ± 0.004 (p 0.62) |
| joint_regression | mt_jura | tr_JointRegressor_auto | 10 | -0.0575 ± 0.12 (p 0.66) | -0.0365 ± 0.046 (p 0.44) | -0.0349 ± 0.029 (p 0.27) | -0.0126 ± 0.017 (p 0.47) |
| joint_regression | mt_jura | tr_JointRegressor_cv5 | 10 | -0.00423 ± 0.017 (p 0.81) | -0.0548 ± 0.06 (p 0.38) | -0.0496 ± 0.057 (p 0.41) | -0.0198 ± 0.021 (p 0.36) |
| joint_regression | mt_rf1 | tr_JointRegressor_auto | 10 | -1.54 ± 2.7 (p 0.58) | -0.00197 ± 0.0081 (p 0.81) | +0.00417 ± 0.012 (p 0.74) | -0.00071 ± 0.0016 (p 0.66) |
| joint_regression | mt_scm20d | tr_JointRegressor_auto | 10 | -0.0135 ± 0.0064 (p 0.065) | -0.0394 ± 0.3 (p 0.9) | -0.118 ± 1.9 (p 0.95) | -0.00908 ± 0.066 (p 0.89) |

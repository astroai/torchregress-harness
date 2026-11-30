# Protocol statistics

Paired tests against the best method of each (dataset, metric), Holm-adjusted, alpha = 0.05; resampled splits use the Nadeau-Bengio correction.  'not worse' counts datasets where a method is best or not significantly worse.

## NLL

6 datasets (california_housing, energy_efficiency, mt_enb, mt_jura, mt_rf1, mt_scm20d), 15 methods; Friedman chi2 = 52.66 (p = 2.2e-06), Iman-Davenport F = 8.402 (p = 3.1e-10), Nemenyi CD = 8.76.

| Method | Mean rank | Best on | Not worse on | Wilcoxon-Holm p vs top |
|:--|--:|--:|--:|--:|
| torchregress_JointRegressor | 1.17 | 5 | 6 / 6 | - |
| torchregress_NSF | 3.50 | 0 | 2 / 6 | 0.44 |
| torchregress_BPF | 4.00 | 0 | 1 / 6 | 0.44 |
| sbi_NSF | 4.67 | 1 | 2 / 6 | 0.44 |
| sbi_zuko_NSF | 6.00 | 0 | 3 / 6 | 0.44 |
| sbi_NPE_NSF | 6.67 | 0 | 1 / 6 | 0.44 |
| pzflow_NSF | 7.17 | 0 | 2 / 6 | 0.44 |
| sbi_MDN | 9.50 | 0 | 2 / 6 | 0.44 |
| torchregress_CopulaSpline | 9.67 | 0 | 3 / 6 | 0.44 |
| torchregress_cINN | 9.92 | 0 | 3 / 6 | 0.44 |
| torchregress_MAF | 10.25 | 0 | 3 / 6 | 0.44 |
| sbi_MAF | 11.00 | 0 | 2 / 6 | 0.44 |
| sbi_zuko_MAF | 12.00 | 0 | 3 / 6 | 0.44 |
| torchregress_MDN | 12.00 | 0 | 2 / 6 | 0.44 |
| torchregress_NFM | 12.50 | 0 | 0 / 6 | 0.44 |

### NLL on california_housing (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **sbi_NSF** | 10 | 0.2044 | 0.026 | 0 | - |
| torchregress_JointRegressor | 10 | 0.2119 | 0.014 | 0.00756 | 1 |
| torchregress_NSF | 10 | 0.2611 | 0.018 | 0.0567 | 0.68 |
| sbi_zuko_NSF | 10 | 0.2622 | 0.017 | 0.0578 | 0.6 |
| sbi_NPE_NSF | 10 | 0.2877 | 0.021 | 0.0833 | 0.25 |
| torchregress_CopulaSpline | 10 | 0.2949 | 0.016 | 0.0905 | 0.42 |
| pzflow_NSF | 10 | 0.3159 | 0.022 | 0.112 | 0.12 |
| sbi_MDN | 10 | 0.3519 | 0.01 | 0.148 | 0.096 |
| torchregress_BPF | 10 | 0.3594 | 0.013 | 0.155 | 0.019 * |
| torchregress_NFM | 10 | 0.6226 | 0.023 | 0.418 | 3.7e-06 * |
| sbi_MAF | 10 | 0.6263 | 0.037 | 0.422 | 0.0011 * |
| torchregress_MDN | 10 | 1.013 | 0.67 | 0.809 | 1 |
| torchregress_MAF | 10 | 1.022 | 0.41 | 0.818 | 1 |
| torchregress_cINN | 10 | 1.022 | 0.41 | 0.818 | 1 |
| sbi_zuko_MAF | 10 | 255.4 | 2.5e+02 | 255 | 1 |

### NLL on energy_efficiency (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | -3.042 | 0.047 | 0 | - |
| pzflow_NSF | 10 | -2.09 | 0.099 | 0.952 | 0.00018 * |
| torchregress_BPF | 10 | -1.76 | 0.077 | 1.28 | 5.4e-05 * |
| sbi_NPE_NSF | 10 | -1.544 | 0.054 | 1.5 | 3.8e-08 * |
| torchregress_NSF | 10 | -1.506 | 0.12 | 1.54 | 9.1e-05 * |
| sbi_NSF | 10 | -1.496 | 0.067 | 1.55 | 6.4e-07 * |
| torchregress_cINN | 10 | -1.456 | 0.082 | 1.59 | 2.5e-05 * |
| sbi_MDN | 10 | -1.248 | 0.093 | 1.79 | 2.4e-05 * |
| torchregress_MAF | 10 | -1.228 | 0.092 | 1.81 | 6.3e-07 * |
| sbi_zuko_MAF | 10 | -1.226 | 0.097 | 1.82 | 6.4e-06 * |
| sbi_zuko_NSF | 10 | -1.208 | 0.13 | 1.83 | 9.1e-05 * |
| torchregress_CopulaSpline | 10 | -1.145 | 0.089 | 1.9 | 8.8e-06 * |
| torchregress_MDN | 10 | -0.8278 | 0.087 | 2.21 | 1.9e-06 * |
| sbi_MAF | 10 | -0.5571 | 0.3 | 2.49 | 0.00092 * |
| torchregress_NFM | 10 | 0.6808 | 0.018 | 3.72 | 1.4e-10 * |

### NLL on mt_enb (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | -3.089 | 0.058 | 0 | - |
| pzflow_NSF | 10 | -2.073 | 0.089 | 1.02 | 0.00044 * |
| torchregress_BPF | 10 | -1.968 | 0.095 | 1.12 | 0.0001 * |
| torchregress_NSF | 10 | -1.649 | 0.17 | 1.44 | 0.0043 * |
| sbi_NPE_NSF | 10 | -1.58 | 0.059 | 1.51 | 3.8e-07 * |
| torchregress_cINN | 10 | -1.507 | 0.14 | 1.58 | 0.0001 * |
| sbi_NSF | 10 | -1.471 | 0.072 | 1.62 | 3.6e-07 * |
| torchregress_MAF | 10 | -1.433 | 0.12 | 1.66 | 6.4e-05 * |
| sbi_zuko_NSF | 10 | -1.384 | 0.1 | 1.7 | 4.1e-06 * |
| sbi_zuko_MAF | 10 | -1.336 | 0.12 | 1.75 | 6.4e-05 * |
| torchregress_CopulaSpline | 10 | -1.305 | 0.099 | 1.78 | 4.8e-06 * |
| sbi_MDN | 10 | -1.263 | 0.077 | 1.83 | 3.3e-06 * |
| torchregress_MDN | 10 | -0.9626 | 0.11 | 2.13 | 2e-05 * |
| sbi_MAF | 10 | -0.9137 | 0.32 | 2.17 | 0.0064 * |
| torchregress_NFM | 10 | 0.6974 | 0.019 | 3.79 | 3.2e-09 * |

### NLL on mt_jura (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | 1.642 | 0.11 | 0 | - |
| torchregress_BPF | 10 | 2.093 | 0.092 | 0.451 | 0.11 |
| torchregress_NSF | 10 | 2.109 | 0.091 | 0.467 | 0.039 * |
| sbi_zuko_NSF | 10 | 2.266 | 0.099 | 0.624 | 0.057 |
| torchregress_CopulaSpline | 10 | 2.383 | 0.29 | 0.741 | 0.41 |
| sbi_MDN | 10 | 2.437 | 0.11 | 0.795 | 0.03 * |
| sbi_NSF | 10 | 2.476 | 0.14 | 0.834 | 0.039 * |
| sbi_NPE_NSF | 10 | 2.59 | 0.15 | 0.948 | 0.033 * |
| torchregress_MDN | 10 | 2.594 | 0.12 | 0.952 | 0.019 * |
| torchregress_cINN | 10 | 2.973 | 0.47 | 1.33 | 0.41 |
| torchregress_MAF | 10 | 3.094 | 0.27 | 1.45 | 0.11 |
| torchregress_NFM | 10 | 3.115 | 0.087 | 1.47 | 0.00032 * |
| pzflow_NSF | 10 | 3.227 | 0.17 | 1.58 | 0.0066 * |
| sbi_MAF | 10 | 3.458 | 0.28 | 1.82 | 0.056 |
| sbi_zuko_MAF | 10 | 4.047 | 0.74 | 2.4 | 0.41 |

### NLL on mt_rf1 (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | -17.61 | 0.15 | 0 | - |
| sbi_NSF | 10 | -16.2 | 0.39 | 1.41 | 0.36 |
| torchregress_NSF | 10 | -14.97 | 0.32 | 2.64 | 0.051 |
| sbi_zuko_NSF | 10 | -14.94 | 0.34 | 2.67 | 0.051 |
| torchregress_BPF | 10 | -14.87 | 0.22 | 2.75 | 0.0021 * |
| sbi_NPE_NSF | 10 | -12.09 | 0.14 | 5.52 | 2.7e-06 * |
| sbi_MAF | 10 | -12.07 | 1.1 | 5.55 | 0.31 |
| torchregress_NFM | 10 | 1.522 | 0.021 | 19.1 | 4.8e-12 * |
| pzflow_NSF | 7 | 4.261 | 5.1 | 21.9 | 0.34 |
| sbi_MDN | 10 | 6.587 | 11 | 24.2 | 1 |
| torchregress_MDN | 10 | 38.55 | 20 | 56.2 | 1 |
| torchregress_cINN | 10 | 83.05 | 68 | 101 | 1 |
| torchregress_MAF | 10 | 5481 | 3.2e+03 | 5.5e+03 | 1 |
| sbi_zuko_MAF | 10 | 2.687e+05 | 2.4e+05 | 2.69e+05 | 1 |
| torchregress_CopulaSpline | 8 | 7.102e+05 | 7.1e+05 | 7.1e+05 | 1 |

### NLL on mt_scm20d (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | -3.511 | 0.052 | 0 | - |
| torchregress_BPF | 10 | -2.418 | 0.12 | 1.09 | 0.00013 * |
| torchregress_NSF | 10 | -2.236 | 0.14 | 1.28 | 0.00013 * |
| sbi_zuko_NSF | 10 | -2.101 | 0.11 | 1.41 | 3.1e-05 * |
| sbi_NSF | 10 | -2.044 | 0.099 | 1.47 | 5.5e-06 * |
| sbi_MAF | 10 | -1.324 | 0.12 | 2.19 | 1.1e-06 * |
| torchregress_MAF | 10 | -1.26 | 0.12 | 2.25 | 3.1e-06 * |
| sbi_zuko_MAF | 10 | -1.145 | 0.15 | 2.37 | 9.5e-06 * |
| torchregress_CopulaSpline | 10 | -0.9745 | 0.11 | 2.54 | 1e-06 * |
| pzflow_NSF | 10 | -0.9264 | 0.15 | 2.59 | 1.7e-06 * |
| torchregress_cINN | 10 | -0.6695 | 0.12 | 2.84 | 4.7e-07 * |
| sbi_NPE_NSF | 10 | -0.1207 | 0.11 | 3.39 | 1.1e-07 * |
| sbi_MDN | 10 | 0.5775 | 0.16 | 4.09 | 7.2e-07 * |
| torchregress_MDN | 10 | 0.8619 | 0.09 | 4.37 | 2.7e-09 * |
| torchregress_NFM | 10 | 6.105 | 0.051 | 9.62 | 1.4e-15 * |

## ES

6 datasets (california_housing, energy_efficiency, mt_enb, mt_jura, mt_rf1, mt_scm20d), 16 methods; Friedman chi2 = 53.18 (p = 3.6e-06), Iman-Davenport F = 7.222 (p = 1.7e-09), Nemenyi CD = 9.42.

| Method | Mean rank | Best on | Not worse on | Wilcoxon-Holm p vs top |
|:--|--:|--:|--:|--:|
| torchregress_JointRegressor | 1.17 | 5 | 5 / 6 | - |
| torchregress_BPF | 3.00 | 0 | 2 / 6 | 0.47 |
| pzflow_NSF | 4.83 | 1 | 4 / 6 | 0.47 |
| torchregress_NSF | 6.33 | 0 | 2 / 6 | 0.47 |
| torchregress_cINN | 6.92 | 0 | 3 / 6 | 0.47 |
| sbi_NSF | 7.33 | 0 | 1 / 6 | 0.47 |
| sbi_zuko_NSF | 7.83 | 0 | 1 / 6 | 0.47 |
| torchregress_MAF | 8.08 | 0 | 3 / 6 | 0.47 |
| sbi_zuko_MAF | 8.33 | 0 | 2 / 6 | 0.47 |
| torchregress_CopulaSpline | 9.00 | 0 | 2 / 6 | 0.47 |
| sbi_MDN | 10.50 | 0 | 1 / 6 | 0.47 |
| sbi_NPE_NSF | 11.17 | 0 | 1 / 6 | 0.47 |
| sbi_MAF | 11.33 | 0 | 4 / 6 | 0.47 |
| torchregress_MDN | 12.17 | 0 | 3 / 6 | 0.47 |
| torchregress_CFM | 13.33 | 0 | 1 / 6 | 0.47 |
| torchregress_NFM | 14.67 | 0 | 0 / 6 | 0.47 |

### ES on california_housing (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | 0.218 | 0.0027 | 0 | - |
| pzflow_NSF | 10 | 0.2245 | 0.0031 | 0.00651 | 0.071 |
| sbi_MDN | 10 | 0.2317 | 0.0027 | 0.0137 | 0.016 * |
| torchregress_MDN | 10 | 0.2317 | 0.0041 | 0.0137 | 0.051 |
| sbi_NSF | 10 | 0.2324 | 0.0036 | 0.0145 | 0.014 * |
| torchregress_BPF | 10 | 0.2327 | 0.0034 | 0.0147 | 0.048 * |
| torchregress_NSF | 10 | 0.2332 | 0.0039 | 0.0152 | 0.048 * |
| torchregress_CopulaSpline | 10 | 0.2347 | 0.0033 | 0.0167 | 0.0025 * |
| sbi_zuko_NSF | 10 | 0.2363 | 0.0038 | 0.0184 | 0.027 * |
| sbi_NPE_NSF | 10 | 0.2403 | 0.0035 | 0.0223 | 0.00034 * |
| sbi_MAF | 10 | 0.2483 | 0.0049 | 0.0303 | 0.027 * |
| sbi_zuko_MAF | 10 | 0.2484 | 0.0053 | 0.0304 | 0.027 * |
| torchregress_MAF | 10 | 0.2493 | 0.0068 | 0.0313 | 0.051 |
| torchregress_cINN | 10 | 0.2493 | 0.0068 | 0.0313 | 0.051 |
| torchregress_NFM | 10 | 0.2558 | 0.0035 | 0.0378 | 9.6e-05 * |
| torchregress_CFM | 10 | 0.2639 | 0.0042 | 0.046 | 0.00042 * |

### ES on energy_efficiency (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | 0.08487 | 0.0023 | 0 | - |
| torchregress_BPF | 10 | 0.1656 | 0.0069 | 0.0807 | 0.0003 * |
| torchregress_cINN | 10 | 0.1699 | 0.0083 | 0.085 | 0.00097 * |
| pzflow_NSF | 10 | 0.1839 | 0.0067 | 0.0991 | 4.4e-05 * |
| torchregress_MAF | 10 | 0.1904 | 0.0084 | 0.105 | 0.0003 * |
| sbi_zuko_MAF | 10 | 0.1951 | 0.0082 | 0.11 | 0.00012 * |
| torchregress_NSF | 10 | 0.21 | 0.011 | 0.125 | 0.0003 * |
| torchregress_CopulaSpline | 10 | 0.2157 | 0.0087 | 0.131 | 9.2e-05 * |
| sbi_NPE_NSF | 10 | 0.2189 | 0.0055 | 0.134 | 5.4e-07 * |
| sbi_NSF | 10 | 0.2191 | 0.0053 | 0.134 | 5.4e-07 * |
| sbi_zuko_NSF | 10 | 0.2249 | 0.0098 | 0.14 | 0.00012 * |
| sbi_MDN | 10 | 0.2325 | 0.0045 | 0.148 | 1.4e-08 * |
| torchregress_MDN | 10 | 0.2379 | 0.0065 | 0.153 | 3.4e-06 * |
| torchregress_CFM | 10 | 0.2702 | 0.011 | 0.185 | 9.2e-05 * |
| torchregress_NFM | 10 | 0.2833 | 0.0046 | 0.198 | 9.6e-08 * |
| sbi_MAF | 10 | 0.357 | 0.1 | 0.272 | 0.19 |

### ES on mt_enb (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | 0.07928 | 0.0034 | 0 | - |
| torchregress_BPF | 10 | 0.15 | 0.0076 | 0.0708 | 0.0015 * |
| torchregress_cINN | 10 | 0.1755 | 0.012 | 0.0962 | 0.0016 * |
| pzflow_NSF | 10 | 0.1843 | 0.0059 | 0.105 | 6.4e-06 * |
| sbi_zuko_MAF | 10 | 0.1898 | 0.011 | 0.111 | 0.0015 * |
| torchregress_MAF | 10 | 0.1902 | 0.0089 | 0.111 | 0.00029 * |
| torchregress_NSF | 10 | 0.2024 | 0.012 | 0.123 | 0.0016 * |
| torchregress_CopulaSpline | 10 | 0.2041 | 0.011 | 0.125 | 0.00036 * |
| sbi_NPE_NSF | 10 | 0.2205 | 0.0043 | 0.141 | 1.9e-07 * |
| sbi_zuko_NSF | 10 | 0.2239 | 0.0082 | 0.145 | 4.6e-06 * |
| sbi_NSF | 10 | 0.2248 | 0.0058 | 0.146 | 5.2e-07 * |
| torchregress_MDN | 10 | 0.2267 | 0.0061 | 0.147 | 3.6e-06 * |
| sbi_MDN | 10 | 0.2277 | 0.0064 | 0.148 | 2e-06 * |
| torchregress_CFM | 10 | 0.2481 | 0.0039 | 0.169 | 4e-09 * |
| torchregress_NFM | 10 | 0.2852 | 0.0048 | 0.206 | 6.1e-07 * |
| sbi_MAF | 10 | 0.3227 | 0.097 | 0.243 | 0.22 |

### ES on mt_jura (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | 0.5957 | 0.016 | 0 | - |
| pzflow_NSF | 10 | 0.6038 | 0.017 | 0.00811 | 0.71 |
| torchregress_BPF | 10 | 0.637 | 0.013 | 0.0412 | 0.095 |
| torchregress_cINN | 10 | 0.6397 | 0.016 | 0.044 | 0.14 |
| torchregress_NSF | 10 | 0.6453 | 0.016 | 0.0496 | 0.095 |
| torchregress_CopulaSpline | 10 | 0.6463 | 0.018 | 0.0505 | 0.14 |
| sbi_zuko_NSF | 10 | 0.6782 | 0.017 | 0.0824 | 0.024 * |
| sbi_zuko_MAF | 10 | 0.6821 | 0.029 | 0.0864 | 0.19 |
| torchregress_MAF | 10 | 0.6881 | 0.03 | 0.0923 | 0.21 |
| sbi_MDN | 10 | 0.6885 | 0.021 | 0.0927 | 0.019 * |
| sbi_NSF | 10 | 0.6975 | 0.025 | 0.102 | 0.024 * |
| sbi_NPE_NSF | 10 | 0.7075 | 0.03 | 0.112 | 0.09 |
| sbi_MAF | 10 | 0.7224 | 0.037 | 0.127 | 0.19 |
| torchregress_MDN | 10 | 0.7341 | 0.031 | 0.138 | 0.09 |
| torchregress_NFM | 10 | 0.7777 | 0.026 | 0.182 | 0.013 * |
| torchregress_CFM | 10 | 0.8027 | 0.025 | 0.207 | 0.013 * |

### ES on mt_rf1 (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | 0.08858 | 0.0024 | 0 | - |
| torchregress_BPF | 10 | 0.0948 | 0.0042 | 0.00622 | 0.79 |
| sbi_NSF | 10 | 0.1362 | 0.011 | 0.0476 | 0.26 |
| sbi_zuko_NSF | 10 | 0.1459 | 0.0085 | 0.0573 | 0.07 |
| torchregress_NSF | 10 | 0.148 | 0.011 | 0.0595 | 0.18 |
| torchregress_MAF | 10 | 0.2095 | 0.026 | 0.121 | 0.26 |
| sbi_MAF | 10 | 0.211 | 0.073 | 0.122 | 0.79 |
| torchregress_cINN | 10 | 0.2252 | 0.025 | 0.137 | 0.18 |
| torchregress_CFM | 10 | 0.2262 | 0.021 | 0.138 | 0.08 |
| sbi_MDN | 10 | 0.2538 | 0.033 | 0.165 | 0.26 |
| sbi_zuko_MAF | 10 | 0.2582 | 0.042 | 0.17 | 0.3 |
| torchregress_CopulaSpline | 9 | 0.2688 | 0.053 | 0.18 | 0.41 |
| sbi_NPE_NSF | 10 | 0.2863 | 0.008 | 0.198 | 3.6e-06 * |
| torchregress_MDN | 10 | 0.2942 | 0.045 | 0.206 | 0.26 |
| torchregress_NFM | 10 | 0.4484 | 0.0024 | 0.36 | 8.8e-11 * |
| pzflow_NSF | 5 | 1.223 | 0.46 | 1.13 | 0.52 |

### ES on mt_scm20d (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **pzflow_NSF** | 10 | 0.8158 | 0.0043 | 0 | - |
| torchregress_JointRegressor | 10 | 0.9158 | 0.0059 | 0.1 | 1.1e-05 * |
| torchregress_BPF | 10 | 0.9276 | 0.0085 | 0.112 | 2.4e-05 * |
| sbi_NSF | 10 | 0.9296 | 0.0062 | 0.114 | 6.4e-06 * |
| sbi_MAF | 10 | 0.9446 | 0.01 | 0.129 | 2.4e-05 * |
| sbi_zuko_NSF | 10 | 0.9556 | 0.0085 | 0.14 | 2.4e-05 * |
| torchregress_NSF | 10 | 0.9653 | 0.0089 | 0.149 | 2.3e-05 * |
| sbi_zuko_MAF | 10 | 0.9721 | 0.0054 | 0.156 | 3.8e-06 * |
| torchregress_MAF | 10 | 0.9797 | 0.0073 | 0.164 | 1.1e-05 * |
| torchregress_cINN | 10 | 0.9903 | 0.0086 | 0.175 | 5.8e-06 * |
| torchregress_CFM | 10 | 1.038 | 0.016 | 0.222 | 6.5e-05 * |
| torchregress_CopulaSpline | 10 | 1.085 | 0.0096 | 0.27 | 1.1e-06 * |
| torchregress_NFM | 10 | 1.086 | 0.0054 | 0.27 | 2.5e-11 * |
| sbi_NPE_NSF | 10 | 1.245 | 0.011 | 0.429 | 8.3e-08 * |
| sbi_MDN | 10 | 1.356 | 0.013 | 0.54 | 2.1e-07 * |
| torchregress_MDN | 10 | 1.392 | 0.022 | 0.576 | 1.3e-06 * |

## VS

5 datasets (energy_efficiency, mt_enb, mt_jura, mt_rf1, mt_scm20d), 16 methods; Friedman chi2 = 51.18 (p = 7.7e-06), Iman-Davenport F = 8.593 (p = 4.8e-10), Nemenyi CD = 10.3.

| Method | Mean rank | Best on | Not worse on | Wilcoxon-Holm p vs top |
|:--|--:|--:|--:|--:|
| torchregress_JointRegressor | 1.40 | 3 | 4 / 5 | - |
| torchregress_BPF | 3.20 | 0 | 2 / 5 | 0.94 |
| pzflow_NSF | 4.60 | 2 | 3 / 5 | 0.94 |
| torchregress_cINN | 5.60 | 0 | 2 / 5 | 0.94 |
| torchregress_NSF | 6.00 | 0 | 2 / 5 | 0.94 |
| torchregress_MAF | 7.00 | 0 | 2 / 5 | 0.94 |
| sbi_NSF | 7.40 | 0 | 2 / 5 | 0.94 |
| sbi_zuko_MAF | 7.40 | 0 | 2 / 5 | 0.94 |
| sbi_zuko_NSF | 8.40 | 0 | 1 / 5 | 0.94 |
| torchregress_CopulaSpline | 9.20 | 0 | 2 / 5 | 0.94 |
| sbi_MAF | 10.00 | 0 | 4 / 5 | 0.94 |
| sbi_NPE_NSF | 11.80 | 0 | 1 / 5 | 0.94 |
| sbi_MDN | 12.40 | 0 | 2 / 5 | 0.94 |
| torchregress_MDN | 12.80 | 0 | 2 / 5 | 0.94 |
| torchregress_CFM | 13.40 | 0 | 1 / 5 | 0.94 |
| torchregress_NFM | 15.40 | 0 | 1 / 5 | 0.94 |

### VS on energy_efficiency (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | 0.01035 | 0.00042 | 0 | - |
| pzflow_NSF | 10 | 0.01576 | 0.00082 | 0.00541 | 0.0099 * |
| torchregress_cINN | 10 | 0.01669 | 0.00072 | 0.00634 | 0.0029 * |
| torchregress_BPF | 10 | 0.01675 | 0.00079 | 0.0064 | 0.0032 * |
| sbi_zuko_MAF | 10 | 0.01806 | 0.00072 | 0.00771 | 9e-05 * |
| torchregress_MAF | 10 | 0.01853 | 0.00072 | 0.00818 | 0.001 * |
| sbi_NSF | 10 | 0.01922 | 0.00068 | 0.00887 | 0.00031 * |
| torchregress_NSF | 10 | 0.02003 | 0.0011 | 0.00968 | 0.0029 * |
| sbi_NPE_NSF | 10 | 0.02036 | 0.00055 | 0.01 | 4.7e-05 * |
| torchregress_CopulaSpline | 10 | 0.02042 | 0.00076 | 0.0101 | 0.0029 * |
| sbi_zuko_NSF | 10 | 0.02198 | 0.00094 | 0.0116 | 0.0016 * |
| torchregress_MDN | 10 | 0.02418 | 0.00091 | 0.0138 | 0.00011 * |
| sbi_MDN | 10 | 0.02449 | 0.0014 | 0.0141 | 0.0016 * |
| sbi_MAF | 10 | 0.02944 | 0.0063 | 0.0191 | 0.15 |
| torchregress_CFM | 10 | 0.04882 | 0.0047 | 0.0385 | 0.0066 * |
| torchregress_NFM | 10 | 0.1026 | 0.0028 | 0.0922 | 5.6e-07 * |

### VS on mt_enb (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | 0.009591 | 0.00064 | 0 | - |
| torchregress_BPF | 10 | 0.01484 | 0.00073 | 0.00525 | 0.0062 * |
| pzflow_NSF | 10 | 0.01501 | 0.00056 | 0.00542 | 0.00048 * |
| torchregress_cINN | 10 | 0.01689 | 0.00093 | 0.0073 | 0.00059 * |
| sbi_zuko_MAF | 10 | 0.0172 | 0.0011 | 0.00761 | 0.0043 * |
| torchregress_MAF | 10 | 0.01766 | 0.00096 | 0.00807 | 0.0011 * |
| torchregress_CopulaSpline | 10 | 0.01828 | 0.0011 | 0.00869 | 0.0024 * |
| torchregress_NSF | 10 | 0.01869 | 0.0011 | 0.00909 | 0.0074 * |
| sbi_NPE_NSF | 10 | 0.01924 | 0.00065 | 0.00965 | 1.6e-05 * |
| sbi_NSF | 10 | 0.01961 | 0.00087 | 0.01 | 0.00014 * |
| sbi_zuko_NSF | 10 | 0.02082 | 0.0014 | 0.0112 | 0.0021 * |
| torchregress_MDN | 10 | 0.02264 | 0.0011 | 0.0131 | 0.00036 * |
| sbi_MDN | 10 | 0.02331 | 0.0012 | 0.0137 | 0.00014 * |
| sbi_MAF | 10 | 0.02485 | 0.0044 | 0.0153 | 0.1 |
| torchregress_CFM | 10 | 0.04244 | 0.0015 | 0.0328 | 1.6e-05 * |
| torchregress_NFM | 10 | 0.1068 | 0.0045 | 0.0972 | 1.8e-05 * |

### VS on mt_jura (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **pzflow_NSF** | 10 | 0.3594 | 0.014 | 0 | - |
| torchregress_JointRegressor | 10 | 0.3615 | 0.014 | 0.0021 | 0.89 |
| torchregress_cINN | 10 | 0.3833 | 0.014 | 0.0239 | 0.49 |
| torchregress_NSF | 10 | 0.3944 | 0.015 | 0.035 | 0.49 |
| torchregress_BPF | 10 | 0.3963 | 0.014 | 0.0369 | 0.49 |
| torchregress_CopulaSpline | 10 | 0.4043 | 0.02 | 0.045 | 0.49 |
| torchregress_MAF | 10 | 0.4048 | 0.018 | 0.0454 | 0.49 |
| sbi_zuko_MAF | 10 | 0.4083 | 0.021 | 0.0489 | 0.49 |
| sbi_MAF | 10 | 0.4197 | 0.019 | 0.0603 | 0.39 |
| sbi_zuko_NSF | 10 | 0.4226 | 0.016 | 0.0632 | 0.039 * |
| sbi_MDN | 10 | 0.432 | 0.02 | 0.0726 | 0.23 |
| torchregress_MDN | 10 | 0.4443 | 0.025 | 0.0849 | 0.26 |
| sbi_NSF | 10 | 0.4479 | 0.026 | 0.0885 | 0.31 |
| torchregress_NFM | 10 | 0.4533 | 0.025 | 0.0939 | 0.11 |
| sbi_NPE_NSF | 10 | 0.4636 | 0.029 | 0.104 | 0.25 |
| torchregress_CFM | 10 | 0.4965 | 0.02 | 0.137 | 0.01 * |

### VS on mt_rf1 (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | 0.09868 | 0.0043 | 0 | - |
| torchregress_BPF | 10 | 0.1041 | 0.007 | 0.00545 | 0.9 |
| sbi_NSF | 10 | 0.1971 | 0.022 | 0.0984 | 0.3 |
| sbi_zuko_NSF | 10 | 0.214 | 0.018 | 0.115 | 0.1 |
| torchregress_NSF | 10 | 0.2156 | 0.022 | 0.117 | 0.27 |
| sbi_MAF | 10 | 0.3433 | 0.17 | 0.245 | 0.9 |
| torchregress_MAF | 10 | 0.3523 | 0.06 | 0.254 | 0.37 |
| torchregress_cINN | 10 | 0.3875 | 0.059 | 0.289 | 0.3 |
| torchregress_CFM | 10 | 0.3914 | 0.061 | 0.293 | 0.3 |
| sbi_MDN | 10 | 0.4807 | 0.083 | 0.382 | 0.3 |
| sbi_zuko_MAF | 10 | 0.4942 | 0.1 | 0.396 | 0.37 |
| torchregress_CopulaSpline | 9 | 0.53 | 0.13 | 0.431 | 0.39 |
| sbi_NPE_NSF | 10 | 0.5475 | 0.019 | 0.449 | 6e-06 * |
| torchregress_MDN | 10 | 0.5796 | 0.12 | 0.481 | 0.37 |
| torchregress_NFM | 10 | 1.462 | 0.012 | 1.36 | 2e-11 * |
| pzflow_NSF | 5 | 3.653 | 1.1 | 3.55 | 0.39 |

### VS on mt_scm20d (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **pzflow_NSF** | 10 | 5.627 | 0.053 | 0 | - |
| torchregress_JointRegressor | 10 | 6.054 | 0.048 | 0.427 | 0.00097 * |
| torchregress_BPF | 10 | 6.2 | 0.073 | 0.573 | 0.00015 * |
| sbi_NSF | 10 | 6.306 | 0.058 | 0.679 | 0.0001 * |
| torchregress_NSF | 10 | 6.44 | 0.069 | 0.813 | 0.00074 * |
| sbi_zuko_NSF | 10 | 6.451 | 0.059 | 0.824 | 0.00015 * |
| sbi_MAF | 10 | 6.482 | 0.076 | 0.855 | 7e-05 * |
| sbi_zuko_MAF | 10 | 6.605 | 0.052 | 0.977 | 5.4e-05 * |
| torchregress_MAF | 10 | 6.606 | 0.052 | 0.979 | 5.8e-06 * |
| torchregress_cINN | 10 | 6.814 | 0.067 | 1.19 | 1.7e-05 * |
| torchregress_CopulaSpline | 10 | 7.311 | 0.065 | 1.68 | 2.5e-07 * |
| torchregress_CFM | 10 | 7.697 | 0.15 | 2.07 | 0.0003 * |
| sbi_NPE_NSF | 10 | 8.421 | 0.1 | 2.79 | 3.9e-07 * |
| torchregress_MDN | 10 | 9.057 | 0.14 | 3.43 | 1.7e-06 * |
| sbi_MDN | 10 | 9.281 | 0.13 | 3.65 | 7.6e-07 * |
| torchregress_NFM | 10 | 10.23 | 0.067 | 4.6 | 1.1e-10 * |

## CRPS

6 datasets (california_housing, energy_efficiency, mt_enb, mt_jura, mt_rf1, mt_scm20d), 16 methods; Friedman chi2 = 53.01 (p = 3.8e-06), Iman-Davenport F = 7.166 (p = 2e-09), Nemenyi CD = 9.42.

| Method | Mean rank | Best on | Not worse on | Wilcoxon-Holm p vs top |
|:--|--:|--:|--:|--:|
| torchregress_JointRegressor | 1.17 | 5 | 5 / 6 | - |
| torchregress_BPF | 3.17 | 0 | 2 / 6 | 0.47 |
| pzflow_NSF | 4.83 | 1 | 4 / 6 | 0.47 |
| torchregress_NSF | 6.17 | 0 | 2 / 6 | 0.47 |
| sbi_NSF | 7.00 | 0 | 1 / 6 | 0.47 |
| torchregress_cINN | 7.08 | 0 | 3 / 6 | 0.47 |
| sbi_zuko_NSF | 7.83 | 0 | 1 / 6 | 0.47 |
| torchregress_MAF | 8.08 | 0 | 3 / 6 | 0.47 |
| sbi_zuko_MAF | 8.33 | 0 | 2 / 6 | 0.47 |
| torchregress_CopulaSpline | 9.17 | 0 | 2 / 6 | 0.47 |
| sbi_MDN | 10.67 | 0 | 1 / 6 | 0.47 |
| sbi_NPE_NSF | 11.00 | 0 | 1 / 6 | 0.47 |
| sbi_MAF | 11.33 | 0 | 4 / 6 | 0.47 |
| torchregress_MDN | 12.17 | 0 | 3 / 6 | 0.47 |
| torchregress_CFM | 13.33 | 0 | 1 / 6 | 0.47 |
| torchregress_NFM | 14.67 | 0 | 0 / 6 | 0.47 |

### CRPS on california_housing (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | 0.218 | 0.0027 | 0 | - |
| pzflow_NSF | 10 | 0.2245 | 0.0031 | 0.00651 | 0.071 |
| sbi_MDN | 10 | 0.2317 | 0.0027 | 0.0137 | 0.016 * |
| torchregress_MDN | 10 | 0.2317 | 0.0041 | 0.0137 | 0.051 |
| sbi_NSF | 10 | 0.2324 | 0.0036 | 0.0145 | 0.014 * |
| torchregress_BPF | 10 | 0.2327 | 0.0034 | 0.0147 | 0.048 * |
| torchregress_NSF | 10 | 0.2332 | 0.0039 | 0.0152 | 0.048 * |
| torchregress_CopulaSpline | 10 | 0.2347 | 0.0033 | 0.0167 | 0.0025 * |
| sbi_zuko_NSF | 10 | 0.2363 | 0.0038 | 0.0184 | 0.027 * |
| sbi_NPE_NSF | 10 | 0.2403 | 0.0035 | 0.0223 | 0.00034 * |
| sbi_MAF | 10 | 0.2483 | 0.0049 | 0.0303 | 0.027 * |
| sbi_zuko_MAF | 10 | 0.2484 | 0.0053 | 0.0304 | 0.027 * |
| torchregress_MAF | 10 | 0.2493 | 0.0068 | 0.0313 | 0.051 |
| torchregress_cINN | 10 | 0.2493 | 0.0068 | 0.0313 | 0.051 |
| torchregress_NFM | 10 | 0.2558 | 0.0035 | 0.0378 | 9.6e-05 * |
| torchregress_CFM | 10 | 0.2639 | 0.0042 | 0.046 | 0.00042 * |

### CRPS on energy_efficiency (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | 0.05053 | 0.0014 | 0 | - |
| torchregress_BPF | 10 | 0.1074 | 0.0049 | 0.0569 | 0.00032 * |
| torchregress_cINN | 10 | 0.1112 | 0.0059 | 0.0606 | 0.00087 * |
| pzflow_NSF | 10 | 0.1212 | 0.0045 | 0.0707 | 3.6e-05 * |
| torchregress_MAF | 10 | 0.1253 | 0.0058 | 0.0747 | 0.00026 * |
| sbi_zuko_MAF | 10 | 0.1285 | 0.0058 | 0.078 | 0.00013 * |
| torchregress_NSF | 10 | 0.1386 | 0.0078 | 0.088 | 0.00032 * |
| torchregress_CopulaSpline | 10 | 0.1422 | 0.0061 | 0.0917 | 0.0001 * |
| sbi_NPE_NSF | 10 | 0.1447 | 0.0038 | 0.0942 | 5.5e-07 * |
| sbi_NSF | 10 | 0.1453 | 0.0036 | 0.0948 | 5.3e-07 * |
| sbi_zuko_NSF | 10 | 0.1489 | 0.0068 | 0.0983 | 0.00013 * |
| sbi_MDN | 10 | 0.1543 | 0.0029 | 0.104 | 7.7e-09 * |
| torchregress_MDN | 10 | 0.1585 | 0.0045 | 0.108 | 3.6e-06 * |
| torchregress_CFM | 10 | 0.1787 | 0.0078 | 0.128 | 9.5e-05 * |
| torchregress_NFM | 10 | 0.1851 | 0.0031 | 0.135 | 8.9e-08 * |
| sbi_MAF | 10 | 0.244 | 0.073 | 0.193 | 0.19 |

### CRPS on mt_enb (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | 0.04759 | 0.0019 | 0 | - |
| torchregress_BPF | 10 | 0.09699 | 0.0054 | 0.0494 | 0.0018 * |
| torchregress_cINN | 10 | 0.1151 | 0.0083 | 0.0675 | 0.0018 * |
| pzflow_NSF | 10 | 0.1217 | 0.0039 | 0.0741 | 5.7e-06 * |
| sbi_zuko_MAF | 10 | 0.1248 | 0.0081 | 0.0772 | 0.0018 * |
| torchregress_MAF | 10 | 0.1253 | 0.0061 | 0.0777 | 0.00033 * |
| torchregress_NSF | 10 | 0.1332 | 0.0082 | 0.0856 | 0.0018 * |
| torchregress_CopulaSpline | 10 | 0.1342 | 0.0075 | 0.0866 | 0.00045 * |
| sbi_NPE_NSF | 10 | 0.146 | 0.0029 | 0.0984 | 1.2e-07 * |
| sbi_zuko_NSF | 10 | 0.1483 | 0.0055 | 0.101 | 5.4e-06 * |
| sbi_NSF | 10 | 0.1491 | 0.0039 | 0.102 | 5.2e-07 * |
| torchregress_MDN | 10 | 0.1507 | 0.0041 | 0.103 | 2.9e-06 * |
| sbi_MDN | 10 | 0.1511 | 0.0044 | 0.103 | 2.4e-06 * |
| torchregress_CFM | 10 | 0.1633 | 0.0025 | 0.116 | 2.3e-09 * |
| torchregress_NFM | 10 | 0.1863 | 0.0033 | 0.139 | 4.8e-07 * |
| sbi_MAF | 10 | 0.2196 | 0.069 | 0.172 | 0.22 |

### CRPS on mt_jura (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | 0.2791 | 0.0068 | 0 | - |
| pzflow_NSF | 10 | 0.2861 | 0.0069 | 0.007 | 0.52 |
| torchregress_BPF | 10 | 0.2993 | 0.0058 | 0.0202 | 0.062 |
| torchregress_NSF | 10 | 0.3028 | 0.0069 | 0.0237 | 0.091 |
| torchregress_cINN | 10 | 0.3037 | 0.007 | 0.0246 | 0.072 |
| torchregress_CopulaSpline | 10 | 0.3048 | 0.0081 | 0.0257 | 0.091 |
| sbi_zuko_NSF | 10 | 0.3184 | 0.0076 | 0.0392 | 0.019 * |
| sbi_zuko_MAF | 10 | 0.3234 | 0.014 | 0.0443 | 0.17 |
| torchregress_MAF | 10 | 0.3249 | 0.014 | 0.0457 | 0.19 |
| sbi_NSF | 10 | 0.326 | 0.011 | 0.0469 | 0.018 * |
| sbi_MDN | 10 | 0.3268 | 0.0097 | 0.0477 | 0.016 * |
| sbi_NPE_NSF | 10 | 0.3297 | 0.012 | 0.0506 | 0.062 |
| sbi_MAF | 10 | 0.3399 | 0.017 | 0.0608 | 0.16 |
| torchregress_MDN | 10 | 0.3465 | 0.014 | 0.0674 | 0.062 |
| torchregress_NFM | 10 | 0.3762 | 0.012 | 0.0971 | 0.0099 * |
| torchregress_CFM | 10 | 0.3949 | 0.012 | 0.116 | 0.0063 * |

### CRPS on mt_rf1 (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **torchregress_JointRegressor** | 10 | 0.02138 | 0.00065 | 0 | - |
| torchregress_BPF | 10 | 0.02522 | 0.001 | 0.00383 | 0.34 |
| sbi_NSF | 10 | 0.03287 | 0.0024 | 0.0115 | 0.2 |
| sbi_zuko_NSF | 10 | 0.03558 | 0.002 | 0.0142 | 0.054 |
| torchregress_NSF | 10 | 0.03647 | 0.0025 | 0.0151 | 0.15 |
| torchregress_MAF | 10 | 0.05392 | 0.0069 | 0.0325 | 0.25 |
| sbi_MAF | 10 | 0.05603 | 0.02 | 0.0346 | 0.49 |
| torchregress_cINN | 10 | 0.05863 | 0.0067 | 0.0373 | 0.16 |
| torchregress_CFM | 10 | 0.06361 | 0.0062 | 0.0422 | 0.06 |
| sbi_MDN | 10 | 0.06634 | 0.0089 | 0.045 | 0.22 |
| sbi_zuko_MAF | 10 | 0.06726 | 0.011 | 0.0459 | 0.31 |
| sbi_NPE_NSF | 10 | 0.06936 | 0.0018 | 0.048 | 4.6e-06 * |
| torchregress_CopulaSpline | 9 | 0.06969 | 0.015 | 0.0483 | 0.34 |
| torchregress_MDN | 10 | 0.07769 | 0.012 | 0.0563 | 0.25 |
| torchregress_NFM | 10 | 0.1278 | 0.00058 | 0.106 | 3.5e-11 * |
| pzflow_NSF | 5 | 0.3355 | 0.15 | 0.314 | 0.49 |

### CRPS on mt_scm20d (resampled splits, n_test/n_train = 0.25)

| Method | Splits | Mean | SE | Diff. to best | Holm p |
|:--|--:|--:|--:|--:|--:|
| **pzflow_NSF** | 10 | 0.1601 | 0.00094 | 0 | - |
| torchregress_JointRegressor | 10 | 0.1827 | 0.0013 | 0.0226 | 1.1e-05 * |
| sbi_NSF | 10 | 0.1861 | 0.0013 | 0.026 | 3.6e-06 * |
| torchregress_BPF | 10 | 0.1863 | 0.0018 | 0.0262 | 1.9e-05 * |
| sbi_MAF | 10 | 0.1913 | 0.0023 | 0.0313 | 1.9e-05 * |
| sbi_zuko_NSF | 10 | 0.1926 | 0.0018 | 0.0325 | 1.9e-05 * |
| torchregress_NSF | 10 | 0.1948 | 0.002 | 0.0348 | 1.3e-05 * |
| sbi_zuko_MAF | 10 | 0.1968 | 0.0012 | 0.0368 | 2.1e-06 * |
| torchregress_MAF | 10 | 0.1985 | 0.0016 | 0.0384 | 9.9e-06 * |
| torchregress_cINN | 10 | 0.2008 | 0.0019 | 0.0408 | 3.6e-06 * |
| torchregress_CFM | 10 | 0.2118 | 0.0034 | 0.0517 | 3.2e-05 * |
| torchregress_CopulaSpline | 10 | 0.2191 | 0.002 | 0.059 | 8.8e-07 * |
| torchregress_NFM | 10 | 0.2209 | 0.0012 | 0.0608 | 1.6e-11 * |
| sbi_NPE_NSF | 10 | 0.2543 | 0.0023 | 0.0942 | 8.8e-08 * |
| sbi_MDN | 10 | 0.2824 | 0.0028 | 0.122 | 1.4e-07 * |
| torchregress_MDN | 10 | 0.292 | 0.0051 | 0.132 | 1.3e-06 * |

`*`: significantly worse than the best method on that dataset.

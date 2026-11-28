# Joint multi-target regression on real images (2026-11-28)

New suite `image_joint` (`suites/image/image_joint.py`) runs `torchregress.joint` on three
real image sets, three seeds each, on CANFAR (one GPU per job, `astroai/base`, pixi `gpu`
environment). Library `torchregress` at `741d1f2` for every number below.

| Dataset | Run | Harness | Wall time (3 seeds) |
|---|---|---|---|
| `camels_mtot` | `release_20261127_1830` | `4327e4b` | ~2.5 h |
| `gz_decals5` | `release_20261127_1828` | `4327e4b` | ~1 h |
| `galaxiesml_joint` | `release_20261127_1343` (replica 2) | `981b2af` | ~4.5 h |

Artifacts: `/arc/projects/astroai/torchregress/harness/runs/<run>/image/image_joint__<dataset>__seed<k>.json`.

**Read this first.**

- **No oracle exists on real data.** Rows are compared with each other and with two
  baselines: an unconditional Gaussian (the image ignored), and the same marginals with
  independent targets (`*_QuantileIndependent`).
- **Units.** Each target is standardised by the training split, and every NLL, score and
  log-volume is in those units, so values are comparable within a dataset, not across
  datasets.
- **What the cells show.** Mean ± standard deviation over seeds 0, 1 and 2.
  - The test split of each set is fixed (loader seed 42).
  - The seed changes the recalibration and calibration rows (except on GalaxiesML,
    whose rows are its published validation split), the network initialisations and
    every Monte Carlo draw.
  - The spread is therefore a training and calibration spread, not a test-sample one.
- **CAMELS clustering.** The 15 maps of a simulation share their six targets, so a CAMELS
  coverage over 1,500 test maps rests on 100 simulations. `Coverage90ClusterSE_*`, the
  sandwich standard error over simulations, is the error to compare with (0.014–0.024
  for the joint regions, 0.010–0.015 for the regions of the targets of interest).
- **Galaxy Zoo complete rows.** "Complete test rows" holds only about 490 of the 2,000 test
  rows: the galaxies on which every one of the eight questions got at least 10 votes. The
  masked table covers every row.
- **GalaxiesML commit.** It ran on harness `981b2af`. The later commits change none of its
  rows:
  - its sampled splits have no missing target, so the masked block does not run;
  - it has no simulation groups;
  - on complete data the EM baseline equals the sample moments that `981b2af` used.
- **Superseded runs.** These ran before the fixes of section 5 and are not used here:
  `release_20261127_1009` (trial), `_1057` (library `6dcd066`), `_1344` (stopped) and
  `_1352` (CAMELS early stopping on maps rather than simulations).

## 1. Datasets: verified sources and licences

The files below were downloaded with the maintainer's approval on 2026-11-27. They are
staged under `/arc/projects/astroai/torchregress/harness/datasets/staged/` by
`scripts/skaha_stage_image_joint.sh` (`canfar_launch_release.sh stage_images`).

- Every Zenodo file is checked against its md5; the CAMELS file is checked against its
  `.npy` header and exact byte count.
- The loaders (`_load_camels_mtot`, `_load_gz_decals5`, `_load_galaxiesml_joint` in
  `src/harness/datasets.py`) have no synthetic fallback: a missing staged copy raises
  `FileNotFoundError` whether or not strict mode is on.

| Set | Source | Files staged (size) | Licence | Login | Targets in the suite |
|---|---|---|---|---|---|
| `camels_mtot` | CAMELS Multifield Dataset, Villaescusa-Navarro et al. 2022 (ApJS 259, 61; arXiv 2109.10915); `users.flatironinstitute.org/~fvillaescusa/priv/DEPnzxoWlaTQ6CjrXqsm0vYi8L7Jy/CMD/2D_maps/data/IllustrisTNG/` | `Maps_Mtot_IllustrisTNG_LH_z=0.00.npy` (3.93 GB: 15,000 maps × 256², float32, 1,000 simulations × 15 slices), `params_LH_IllustrisTNG.txt` (48 KB) | **None stated for the data.** The MIT text on the CMD docs covers the software; cite the paper. | no | Ωm, σ8 (of interest); log10 A_SN1, A_AGN1, A_SN2, A_AGN2 (nuisance; log-uniform priors) |
| `gz_decals5` | Galaxy Zoo DECaLS, Walmsley et al. 2022 (MNRAS 509, 3966); Zenodo 10.5281/zenodo.4573248 v0.0.2 | `gz_decals_volunteers_5.parquet` (40.5 MB, 253,286 galaxies), `gz_decals_dr5_png_part1.zip` (27.8 GB, 91,481 PNGs at 424²); staged as `images_128.npy` (71,883 catalogue galaxies, 128², uint8) + `catalog_128.csv` | CC-BY-4.0 | no | 8 vote fractions: smooth; edge-on yes; spiral yes; bar strong; bar weak; round; in-between; merging none |
| `galaxiesml_joint` | GalaxiesML, Do et al. 2024 (arXiv 2410.00271); Zenodo 10.5281/zenodo.13878122 (v6.1) | `5x64x64_{training,validation,testing}_with_morphology.hdf5` (16.9 + 3.4 + 3.4 GB; 204,573 / 40,914 / 40,914 rows; `image` [N, 5, 64, 64] float32), `5x127x127_*_with_morphology.csv` (188 MB) | CC-BY-4.0 | no | spec-z (of interest); i-band cmodel magnitude, log10 half-light radius, Sérsic index, ellipticity |

How each set is used:

- **`camels_mtot`** splits by simulation: 100 test, 90 recalibration, 90 calibration and
  720 training simulations (10,800 maps). Images are log10 Mtot, standardised.
- **`gz_decals5`** keeps galaxies with at least 20 smooth-or-featured votes and no
  `wrong_size_warning`: 19,099 of the 71,883 staged.
  - Splits: 12,988 train, 1,623 recalibration, 1,623 calibration, and 2,000 test (a
    random subset of the 2,865 test galaxies).
  - Missingness: a fraction counts as observed when its question got at least 10 votes,
    so 68.9% of the entries are observed and 26% of the rows are complete. The test rows
    fall into seven masks.
  - One answer per question is dropped, because a question's fractions sum to one. The
    smooth and featured fractions correlate at −0.96.
  - Part 1 of the Zenodo images is a slice of the sky (by right ascension), not a random
    subset.
- **`galaxiesml_joint`** uses 40,000 training rows (block-sampled), 2,000 + 2,000
  validation rows (recalibration and calibration) and 2,000 test rows.
  - Images: arcsinh(flux / 3σ_sky) per band, then standardised.
  - Missingness is negligible: Source Extractor failures (all-zero structural columns)
    are 1 in 40,914 test rows in the i band and 0.6% in the y band. GalaxiesML is
    therefore a set of strongly correlated targets (Spearman spec-z / i magnitude 0.80,
    spec-z / log size −0.74), not a missing-target set.

**Considered and rejected:**

- **Biwi Kinect head pose.** The Hugging Face `ETHZurich/biwi_kinect_head_pose` copy (~6 GB)
  is non-commercial ("other"). The ETH page returned 403 and the Kaggle mirror is gone. Its
  targets are rotation matrices, not angles.
- **AFLW2000-3D / 300W-LP.** The AFLW agreement form is required; non-commercial, no
  redistribution.
- **Kaggle Facial Keypoints.** 7,049 images at 96², 30 coordinates, 70% of rows incomplete.
  The best face set with real missing coordinates, but it needs a Kaggle login and
  competition-rule acceptance.
- **SustainBench DHS.** No licence found.
- **IMDB-WIKI.** Single target.
- **Galaxy Zoo mirrors.** The `mwalmsley/gz_desi` and `gz_evo` Hugging Face mirrors are
  CC-BY-NC-SA. `BigBang/galaxyzoo-decals` does not exist (HTTP 401). The galaxy-datasets
  Dropbox tarball (11.2 GB of JPG) has no stated data licence.

## 2. What the suite runs

**Route A, frozen embeddings.**

- **Embeddings.** DINOv2 ViT-S/14 (`timm vit_small_patch14_dinov2.lvd142m`, 224 px,
  ImageNet normalisation; bands mapped to RGB by the loader) embeds every image once.
  This takes 55 s on CAMELS, 64 s on Galaxy Zoo and 159 s on GalaxiesML.
- **Estimator rows.** `JointRegressor` runs on the standardised 384-d embeddings: `auto`
  plus each single head (`gaussian`, `mixture`, `flow`, `sklar`, `energy`), with the
  `joint_regression` budget.
- **Quantile rows.** `QuantileNetworkEngine` marginals (trained on the masked targets) are
  joined by a `GaussianCopula` fitted on the complete recalibration rows, or by
  independence.
- **Interest-only row.** `JointRegressor("auto")` is fitted on the targets of interest
  alone.

**Route B, end to end.**

- **Network.** A torchvision ResNet18 trained from scratch:
  - input channels adapted, 128-d output, dihedral augmentation;
  - AdamW at 1e-3, at most 60 epochs, early stopping with patience 8;
  - the early-stopping rows are 10% of the training rows, taken as whole simulations on
    CAMELS.
- **Heads**, each turned into a predictive by `as_joint`:
  - `cnn_Gaussian`: mean and Cholesky factor, masked NLL through
    `GaussianJoint.log_prob(mask=)` in float64; `as_joint(MultivariateGaussianLoss(),
    (mean, cov))`.
  - `cnn_Flow`: `NormalizingFlowLoss` with a 3-transform NSF on complete rows only.
  - `cnn_Quantile`: `MultiQuantileLoss`, 21 monotone quantiles, masked; Gaussian copula
    fitted on the recalibration rows.
  - `cnn_QuantileIndependent`: the same network with independent targets.
  - `cnn_CopulaSpline`: `GaussianCopulaSplineHead` with its exact masked NLL.

**Baseline.** `baseline_UnconditionalGaussian`: the maximum-likelihood Gaussian of the
training targets with missing entries (EM).

**Regions and scores.** Every row gets split-conformal 90% regions (`JointConformal`) for
each applicable score, calibrated on the calibration split, and is scored like
`joint_regression`:

- log score, energy score and variogram score (p = 0.5);
- dependence error;
- coverage and log-volume per score;
- worst-slab coverage over the first 32 principal components of the frozen embedding (the
  same features for every row).

With missing targets the suite also reports the masked log score per observed entry,
CRPS of the observed entries, masked regions and their coverage per missingness pattern.
With targets of interest it reports the marginal density, the region on the marginal, the
projection of the joint Mahalanobis ellipsoid and the estimator's `region(interest=...)`.

## 3. Findings

1. **Both routes beat the image-blind baseline on every set, by a lot.** Best NLL per set:

   | Set | Baseline | Route A best | Route B best |
   |---|---|---|---|
   | CAMELS | 8.68 | 5.70 ± 0.05 (`auto`) | 5.89 ± 0.44 (copula spline) |
   | Galaxy Zoo, complete rows | 9.19 | 3.18 ± 0.02 (`flow`) | 2.51 ± 0.34 (copula spline) |
   | Galaxy Zoo, every row (masked NLL per observed target) | 1.29 | 0.445 (`sklar`) | 0.197 ± 0.060 (copula spline) |
   | GalaxiesML | 6.02 | −0.50 ± 0.06 (`auto`) | −4.57 ± 0.70 (`cnn_Flow`) |

   The energy score of the conditional rows is 1.39–1.52 on CAMELS (baseline 1.73),
   1.23–1.46 on Galaxy Zoo (baseline 1.72) and 0.27–0.61 on GalaxiesML (baseline 1.38).
   The one exception is `cnn_Gaussian` on GalaxiesML (finding 9).

2. **Which route wins depends on the images.**
   - **GalaxiesML:** frozen DINOv2 features of 64 px five-band cutouts lose most of the
     information. End-to-end CNNs reach NLL −2.5 to −4.6 against −0.5 at best for
     Route A, and an energy score of 0.27–0.30 against 0.56.
   - **CAMELS:** the routes are level within the seed spread. Route A has the best NLL
     (`auto` 5.70 ± 0.05); Route B's best is 5.89 ± 0.44, with a much larger seed spread.
     Energy scores are 1.39–1.43 for both.
   - **Galaxy Zoo:** Route B leads on every score. Copula spline: NLL 2.51, masked 0.197
     per target. Quantile: energy score 1.23 against 1.37–1.43 for Route A.

3. **`JointRegressor("auto")` is the best Route A row on CAMELS and GalaxiesML, but not on
   Galaxy Zoo, and it is slow.**
   - With missing targets it leaves the flow head out (documented), so on Galaxy Zoo
     the single flow head, trained on the complete rows only, has a better
     complete-row NLL (3.18 against 5.16). The Sklar head has a better masked NLL
     (0.445 against 0.504).
   - Training takes 306 s (CAMELS), 153 s (Galaxy Zoo) and 1,430 s (GalaxiesML, 40,000
     rows), against 10–335 s for its single heads.
   - Its own conformal region covers 0.885–0.905 wherever it was scored.

4. **Modelling dependence pays off in the dependence error, the log score and the region
   volume, not in the energy or variogram scores.** Same marginals, copula against
   independence:

   | Set | Dependence error | NLL | Default log-volume |
   |---|---|---|---|
   | Galaxy Zoo, embedding marginals | 1.49 → 0.43 | 7.19 → 6.69 (masked 0.785 → 0.737) | 8.37 → 7.92 |
   | Galaxy Zoo, CNN marginals | 1.35 → 0.53 | 6.87 → 6.54 | 7.77 → 7.34 |
   | GalaxiesML, embedding marginals | 0.61 → 0.21 | 0.89 → 0.81 | – |
   | GalaxiesML, CNN marginals | 0.46 → 0.18 | −2.66 → −2.73 | – |
   | CAMELS, embedding marginals | 0.59 → 0.47 | 6.40 → 6.39 (no change) | – |
   | CAMELS, CNN marginals | 0.77 → 0.47 | 8.35 → 8.25 | – |

   The energy score changes by at most 0.005 and the variogram score by at most 0.015 in
   every case, both within one seed standard deviation. This matches
   arXiv 2101.12693 (Ziel and Berk): these scores barely register dependence errors.

5. **Nuisance targets (CAMELS: 2 of interest, 4 nuisance).**
   - **The interest-only `JointRegressor` gives the best embedding-based marginal of
     (Ωm, σ8).** NLL_interest 0.379 ± 0.009 and log-volume 0.19, against 0.60–0.84 and
     0.37–0.92 for the marginals of the six-target embedding rows. On these features,
     fitting the four feedback parameters jointly costs about 0.2 nats on the parameters
     of interest.
   - **The CNN copula spline's marginal is better on average but unstable:**
     0.29 ± 0.31.
   - **GalaxiesML (spec-z alone):** interest-only −0.59 against −0.51 for the best
     six-target embedding row, and −0.80 for the CNN copula spline.
   - **Projecting the joint Mahalanobis ellipsoid over-covers.** Coverage is 0.97–1.00,
     and the projection is larger than the Mahalanobis region calibrated on the marginal
     itself by 0.45–1.0 nats on CAMELS (2.1 for the energy head) and 0.36–0.94 on
     GalaxiesML, as in the tabular nuisance designs.
   - **Every region calibrated for the targets of interest covers 0.88–0.93.**

6. **Coverage holds on Galaxy Zoo and GalaxiesML; CAMELS sits a little under nominal and
   the evidence is not conclusive.**
   - **GalaxiesML:** default regions cover 0.885–0.913.
   - **Galaxy Zoo:** 0.862–0.918 on the complete rows; 0.883–0.907 masked, except the
     energy head (finding 8).
   - **CAMELS joint regions:** 0.840–0.889. The unconditional baseline gives 0.897.
     - With cluster errors of 0.015–0.024, most rows are 1 to 2.5 errors low.
     - All rows share the same 100 test simulations, so their shortfalls are one draw,
       not independent evidence.
     - The interest regions on the same simulations cover 0.88–0.90 (cluster error
       0.010–0.015).
   - **Worst-slab coverage:** 0.78–0.93 across sets.
   - **HPD calibration:** the HPD-level KS test has mean p < 0.01 for 28 of the 39 rows
     with a density. The predictives are miscalibrated in shape even where the conformal
     regions cover. The clearest passes are `auto` on Galaxy Zoo (p 0.44) and on
     GalaxiesML (0.37), and the GalaxiesML copula-spline, flow and mixture heads
     (0.26, 0.21, 0.13).

7. **Real missing targets (Galaxy Zoo): masked conformal coverage is right on average and
   can be badly wrong per pattern.**
   - **Heads trained with masks:** Gaussian, mixture, Sklar, quantile and copula spline
     keep every mask pattern between 0.82 and 0.94.
   - **The two flow heads, trained on complete rows only:** their worst pattern covers
     0.12–0.22, while their marginal masked coverage is 0.89–0.90.
     - The worst pattern answers only smooth, edge-on and merging (mask `11000001`,
       n ≈ 58).
     - The complete rows are the galaxies on which volunteers disagreed, so a flow
       trained on them misdescribes the other patterns.
   - **The EM baseline:** its worst pattern covers 0.04. Missingness follows the
     answers, and a model that ignores the image cannot follow it.

8. **The energy head's masked region is the whole space (library issue).**
   - On Galaxy Zoo, `embed_JointRegressor_energy` gets a masked Mahalanobis threshold of
     exactly 1.0 in all three seeds, with 11–23% of calibration scores tied at 1.0.
   - The masked Mahalanobis score is a χ² CDF, which rounds to 1 for large distances.
     A threshold equal to the score's maximum covers everything: coverage 1.000, infinite
     volume.
   - `JointRegressor("energy").region(...)` with missing targets has the same defect
     (`RegionCoverage90Masked` = 1.000).
   - The suite now reports `ThresholdMasked_*` and `TiedAtThresholdMasked_*` so this is
     visible. The fix belongs in `torchregress.joint` (score in a non-saturating form,
     for example −log of the χ² survival function).

9. **Route B is unstable across seeds, and the Gaussian CNN head draws badly on
   GalaxiesML.**
   - **Seed spread:** with no learning-rate schedule and no tuning, the CNNs early-stop
     after 9–27 epochs on CAMELS. Their NLL varies by ±0.3 to ±1.5 nats across seeds
     (`cnn_Quantile` 8.25 ± 1.50, `cnn_Gaussian` 7.74 ± 1.33).
   - **Gaussian draws on GalaxiesML:** `cnn_Gaussian` has a good NLL (−2.54) but an
     energy score of 2.24 ± 0.96 and a variogram score of 21.9 ± 9.3. Both are worse than
     the unconditional baseline: some rows' predicted covariances produce wild draws.
     Not diagnosed further.
   - **Quantile rows:** their NLL (CAMELS 8.25, Galaxy Zoo 6.54) is poor despite good
     energy and variogram scores. The quantile marginals' tails are knot-interpolated,
     and the log score penalises them.

## 4. Tables

Cell abbreviations:

- **Cov90 / LogVol90:** the row's default score (Latent, HPD or SampleBall, as
  `JointRegressor` picks it).
- **Cov90 Maha:** the Mahalanobis region.
- **WSC90:** worst-slab coverage.
- **own region:** the estimator's own `region()`.
- **"–":** not applicable (no density, or not an estimator row).

### 4.1 camels_mtot (6 targets; 2 of interest)

**Complete test rows**

| Row | NLL | ES | VS | DepErr | Cov90 | LogVol90 | Cov90 Maha | WSC90 | train s |
|---|---|---|---|---|---|---|---|---|---|
| `embed_JointRegressor_auto` | 5.697 ± 0.050 | 1.402 ± 0.007 | 2.476 ± 0.024 | 0.377 ± 0.021 | 0.873 ± 0.033 | 5.362 ± 0.142 | 0.866 ± 0.017 | 0.824 ± 0.101 | 306 ± 2 |
| `embed_JointRegressor_gaussian` | 6.458 ± 0.042 | 1.422 ± 0.006 | 2.511 ± 0.025 | 0.347 ± 0.019 | 0.882 ± 0.012 | 6.334 ± 0.104 | 0.882 ± 0.012 | 0.882 ± 0.021 | 10 ± 0 |
| `embed_JointRegressor_mixture` | 6.831 ± 0.016 | 1.429 ± 0.011 | 2.520 ± 0.018 | 0.406 ± 0.076 | 0.866 ± 0.035 | 6.570 ± 0.272 | 0.864 ± 0.018 | 0.861 ± 0.038 | 16 ± 1 |
| `embed_JointRegressor_flow` | 5.919 ± 0.085 | 1.431 ± 0.007 | 2.525 ± 0.032 | 0.364 ± 0.031 | 0.854 ± 0.018 | 5.883 ± 0.071 | 0.872 ± 0.003 | 0.799 ± 0.084 | 49 ± 2 |
| `embed_JointRegressor_sklar` | 6.059 ± 0.104 | 1.427 ± 0.004 | 2.520 ± 0.025 | 0.330 ± 0.023 | 0.840 ± 0.022 | 5.774 ± 0.073 | 0.872 ± 0.019 | 0.816 ± 0.021 | 79 ± 2 |
| `embed_JointRegressor_energy` | – | 1.491 ± 0.013 | 2.632 ± 0.039 | 1.367 ± 0.147 | 0.862 ± 0.036 | 7.858 ± 0.075 | 0.884 ± 0.016 | 0.839 ± 0.073 | 8 ± 2 |
| `embed_QuantileGaussianCopula` | 6.386 ± 0.027 | 1.437 ± 0.006 | 2.522 ± 0.015 | 0.473 ± 0.080 | 0.853 ± 0.027 | 6.623 ± 0.166 | 0.862 ± 0.023 | 0.830 ± 0.019 | 7 ± 3 |
| `embed_QuantileIndependent` | 6.404 ± 0.013 | 1.437 ± 0.006 | 2.527 ± 0.015 | 0.593 ± 0.034 | 0.839 ± 0.016 | 6.565 ± 0.086 | 0.859 ± 0.014 | 0.828 ± 0.023 | 7 ± 3 |
| `embed_JointRegressor_interest` | – | – | – | – | – | – | – | – | 304 ± 7 |
| `cnn_Gaussian` | 7.740 ± 1.329 | 1.517 ± 0.087 | 2.706 ± 0.182 | 0.459 ± 0.018 | 0.878 ± 0.027 | 7.355 ± 1.695 | 0.878 ± 0.027 | 0.830 ± 0.071 | 257 ± 76 |
| `cnn_Flow` | 6.473 ± 0.345 | 1.489 ± 0.017 | 2.598 ± 0.065 | 0.520 ± 0.054 | 0.860 ± 0.019 | 6.416 ± 0.435 | 0.854 ± 0.034 | 0.829 ± 0.025 | 193 ± 24 |
| `cnn_CopulaSpline` | 5.887 ± 0.441 | 1.429 ± 0.050 | 2.496 ± 0.053 | 0.485 ± 0.098 | 0.873 ± 0.014 | 5.478 ± 0.240 | 0.860 ± 0.030 | 0.835 ± 0.044 | 336 ± 144 |
| `cnn_Quantile` | 8.249 ± 1.503 | 1.393 ± 0.045 | 2.471 ± 0.119 | 0.473 ± 0.107 | 0.888 ± 0.034 | 6.352 ± 0.580 | 0.903 ± 0.026 | 0.828 ± 0.043 | 432 ± 62 |
| `cnn_QuantileIndependent` | 8.350 ± 1.363 | 1.393 ± 0.045 | 2.475 ± 0.118 | 0.769 ± 0.118 | 0.889 ± 0.016 | 6.516 ± 0.543 | 0.892 ± 0.021 | 0.775 ± 0.061 | 432 ± 62 |
| `baseline_UnconditionalGaussian` | 8.676 ± 0.008 | 1.729 ± 0.005 | 2.670 ± 0.019 | 0.522 ± 0.038 | 0.897 ± 0.006 | 8.362 ± 0.073 | 0.897 ± 0.006 | 0.870 ± 0.038 | 0 ± 0 |

**Targets of interest**

| Row | NLL_interest | Cov90 | LogVol90 | ProjCov90 | ProjLogVol90 | own region |
|---|---|---|---|---|---|---|
| `embed_JointRegressor_auto` | – | 0.892 ± 0.010 | 0.539 ± 0.002 | 0.993 ± 0.001 | 1.159 ± 0.011 | 0.905 ± 0.009 |
| `embed_JointRegressor_gaussian` | 0.656 ± 0.034 | 0.896 ± 0.019 | 0.469 ± 0.103 | 0.994 ± 0.000 | 1.359 ± 0.050 | 0.903 ± 0.014 |
| `embed_JointRegressor_mixture` | 0.667 ± 0.029 | 0.885 ± 0.009 | 0.453 ± 0.067 | 0.993 ± 0.001 | 1.385 ± 0.040 | 0.897 ± 0.016 |
| `embed_JointRegressor_flow` | – | 0.896 ± 0.002 | 0.632 ± 0.075 | 0.991 ± 0.003 | 1.279 ± 0.079 | 0.907 ± 0.011 |
| `embed_JointRegressor_sklar` | 0.596 ± 0.023 | 0.882 ± 0.007 | 0.368 ± 0.070 | 0.989 ± 0.002 | 1.255 ± 0.028 | 0.899 ± 0.015 |
| `embed_JointRegressor_energy` | – | 0.902 ± 0.009 | 0.917 ± 0.027 | 1.000 ± 0.000 | 3.029 ± 0.150 | 0.901 ± 0.005 |
| `embed_QuantileGaussianCopula` | 0.810 ± 0.016 | 0.889 ± 0.022 | 0.842 ± 0.092 | 0.996 ± 0.001 | 1.840 ± 0.046 | – |
| `embed_QuantileIndependent` | 0.835 ± 0.020 | 0.886 ± 0.020 | 0.883 ± 0.089 | 0.995 ± 0.002 | 1.820 ± 0.014 | – |
| `embed_JointRegressor_interest` | 0.379 ± 0.009 | 0.887 ± 0.005 | 0.190 ± 0.034 | – | – | 0.889 ± 0.011 |
| `cnn_Gaussian` | 1.645 ± 1.292 | 0.902 ± 0.020 | 0.985 ± 1.082 | 0.973 ± 0.021 | 1.474 ± 0.874 | – |
| `cnn_Flow` | – | 0.899 ± 0.003 | 1.049 ± 0.265 | 0.987 ± 0.008 | 1.500 ± 0.253 | – |
| `cnn_CopulaSpline` | 0.288 ± 0.310 | 0.887 ± 0.014 | -0.032 ± 0.331 | 0.981 ± 0.005 | 0.702 ± 0.207 | – |
| `cnn_Quantile` | 2.379 ± 1.747 | 0.899 ± 0.008 | 0.695 ± 0.567 | 0.974 ± 0.023 | 1.143 ± 0.102 | – |
| `cnn_QuantileIndependent` | 2.520 ± 1.566 | 0.896 ± 0.005 | 0.792 ± 0.479 | 0.971 ± 0.020 | 1.161 ± 0.083 | – |
| `baseline_UnconditionalGaussian` | 2.860 ± 0.010 | 0.930 ± 0.017 | 2.509 ± 0.087 | 1.000 ± 0.000 | 3.390 ± 0.024 | – |
### 4.2 gz_decals5 (8 targets, 31% of entries missing)

**Complete test rows**

| Row | NLL | ES | VS | DepErr | Cov90 | LogVol90 | Cov90 Maha | WSC90 | train s |
|---|---|---|---|---|---|---|---|---|---|
| `embed_JointRegressor_auto` | 5.155 ± 0.026 | 1.412 ± 0.010 | 3.902 ± 0.033 | 0.338 ± 0.019 | 0.886 ± 0.017 | 5.860 ± 0.043 | 0.863 ± 0.011 | 0.883 ± 0.037 | 153 ± 9 |
| `embed_JointRegressor_gaussian` | 6.578 ± 0.152 | 1.421 ± 0.006 | 3.975 ± 0.029 | 0.450 ± 0.021 | 0.867 ± 0.012 | 6.843 ± 0.197 | 0.867 ± 0.012 | 0.861 ± 0.058 | 22 ± 1 |
| `embed_JointRegressor_mixture` | 5.765 ± 0.077 | 1.433 ± 0.006 | 4.023 ± 0.055 | 0.462 ± 0.069 | 0.880 ± 0.026 | 6.500 ± 0.307 | 0.873 ± 0.004 | 0.879 ± 0.055 | 28 ± 1 |
| `embed_JointRegressor_flow` | 3.181 ± 0.021 | 1.367 ± 0.018 | 3.708 ± 0.041 | 0.516 ± 0.039 | 0.872 ± 0.014 | 6.116 ± 0.244 | 0.865 ± 0.019 | 0.835 ± 0.020 | 25 ± 3 |
| `embed_JointRegressor_sklar` | 4.085 ± 0.222 | 1.424 ± 0.017 | 3.931 ± 0.018 | 0.498 ± 0.076 | 0.862 ± 0.009 | 6.540 ± 0.153 | 0.865 ± 0.009 | 0.862 ± 0.033 | 48 ± 2 |
| `embed_JointRegressor_energy` | – | 1.460 ± 0.004 | 4.131 ± 0.065 | 1.533 ± 0.165 | 0.869 ± 0.020 | 9.898 ± 0.150 | 0.887 ± 0.003 | 0.892 ± 0.034 | 11 ± 1 |
| `embed_QuantileGaussianCopula` | 6.689 ± 0.048 | 1.409 ± 0.009 | 3.919 ± 0.024 | 0.428 ± 0.048 | 0.873 ± 0.031 | 7.917 ± 0.447 | 0.875 ± 0.013 | 0.843 ± 0.008 | 11 ± 0 |
| `embed_QuantileIndependent` | 7.194 ± 0.033 | 1.414 ± 0.010 | 3.933 ± 0.018 | 1.488 ± 0.030 | 0.890 ± 0.019 | 8.366 ± 0.246 | 0.879 ± 0.019 | 0.929 ± 0.060 | 11 ± 0 |
| `cnn_Gaussian` | 5.120 ± 0.397 | 1.402 ± 0.326 | 6.862 ± 6.037 | 0.608 ± 0.054 | 0.906 ± 0.019 | 5.842 ± 0.265 | 0.906 ± 0.019 | 0.904 ± 0.031 | 207 ± 4 |
| `cnn_Flow` | 4.350 ± 0.504 | 1.384 ± 0.061 | 3.713 ± 0.144 | 1.281 ± 0.124 | 0.887 ± 0.027 | 6.840 ± 0.675 | 0.887 ± 0.023 | 0.865 ± 0.036 | 57 ± 17 |
| `cnn_CopulaSpline` | 2.513 ± 0.337 | 1.267 ± 0.067 | 3.521 ± 0.207 | 0.445 ± 0.029 | 0.885 ± 0.021 | 5.042 ± 0.223 | 0.902 ± 0.015 | 0.907 ± 0.034 | 277 ± 73 |
| `cnn_Quantile` | 6.542 ± 0.479 | 1.228 ± 0.069 | 3.365 ± 0.207 | 0.529 ± 0.092 | 0.916 ± 0.017 | 7.335 ± 0.358 | 0.906 ± 0.002 | 0.933 ± 0.050 | 233 ± 110 |
| `cnn_QuantileIndependent` | 6.871 ± 0.462 | 1.232 ± 0.068 | 3.371 ± 0.201 | 1.353 ± 0.021 | 0.918 ± 0.018 | 7.766 ± 0.320 | 0.909 ± 0.001 | 0.907 ± 0.066 | 233 ± 110 |
| `baseline_UnconditionalGaussian` | 9.189 ± 0.008 | 1.719 ± 0.004 | 4.674 ± 0.006 | 1.104 ± 0.017 | 0.877 ± 0.021 | 9.214 ± 0.160 | 0.877 ± 0.021 | 0.916 ± 0.011 | 0 ± 0 |

**Every test row, observed entries only**

| Row | NLL/target | CRPSObs | Cov90Masked Maha | LogVol90Masked Maha | worst pattern | best pattern | own region |
|---|---|---|---|---|---|---|---|
| `embed_JointRegressor_auto` | 0.504 ± 0.007 | 0.361 ± 0.000 | 0.883 ± 0.003 | 5.855 ± 0.086 | 0.829 ± 0.005 | 0.921 ± 0.003 | 0.885 ± 0.012 |
| `embed_JointRegressor_gaussian` | 0.708 ± 0.015 | 0.381 ± 0.005 | 0.886 ± 0.010 | 6.398 ± 0.137 | 0.827 ± 0.009 | 0.925 ± 0.020 | 0.889 ± 0.014 |
| `embed_JointRegressor_mixture` | 0.577 ± 0.011 | 0.368 ± 0.001 | 0.886 ± 0.001 | 6.075 ± 0.103 | 0.829 ± 0.012 | 0.926 ± 0.002 | 0.886 ± 0.011 |
| `embed_JointRegressor_flow` | – | 0.456 ± 0.004 | 0.895 ± 0.004 | 8.964 ± 0.649 | 0.218 ± 0.127 | 0.958 ± 0.020 | 0.884 ± 0.008 |
| `embed_JointRegressor_sklar` | 0.445 ± 0.024 | 0.356 ± 0.002 | 0.889 ± 0.009 | 6.996 ± 0.255 | 0.843 ± 0.012 | 0.922 ± 0.012 | 0.887 ± 0.018 |
| `embed_JointRegressor_energy` | – | 0.377 ± 0.002 | 1.000 ± 0.000 | – | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| `embed_QuantileGaussianCopula` | 0.737 ± 0.010 | 0.361 ± 0.003 | 0.887 ± 0.007 | 7.577 ± 0.059 | 0.820 ± 0.031 | 0.921 ± 0.014 | – |
| `embed_QuantileIndependent` | 0.785 ± 0.012 | 0.361 ± 0.003 | 0.885 ± 0.009 | 8.200 ± 0.083 | 0.850 ± 0.015 | 0.908 ± 0.018 | – |
| `cnn_Gaussian` | 0.519 ± 0.028 | 0.364 ± 0.082 | 0.903 ± 0.014 | 5.225 ± 0.271 | 0.835 ± 0.024 | 0.933 ± 0.015 | – |
| `cnn_Flow` | – | 0.493 ± 0.042 | 0.894 ± 0.013 | 10.297 ± 0.835 | 0.115 ± 0.064 | 0.981 ± 0.001 | – |
| `cnn_CopulaSpline` | 0.197 ± 0.060 | 0.306 ± 0.017 | 0.904 ± 0.007 | 4.907 ± 0.373 | 0.845 ± 0.028 | 0.932 ± 0.014 | – |
| `cnn_Quantile` | 0.718 ± 0.111 | 0.307 ± 0.022 | 0.907 ± 0.009 | 6.193 ± 0.866 | 0.847 ± 0.023 | 0.936 ± 0.009 | – |
| `cnn_QuantileIndependent` | 0.747 ± 0.097 | 0.308 ± 0.022 | 0.906 ± 0.003 | 6.585 ± 0.826 | 0.873 ± 0.018 | 0.929 ± 0.004 | – |
| `baseline_UnconditionalGaussian` | 1.286 ± 0.003 | 0.595 ± 0.002 | 0.888 ± 0.013 | 10.084 ± 0.100 | 0.037 ± 0.017 | 0.950 ± 0.007 | – |
### 4.3 galaxiesml_joint (5 targets; spec-z of interest)

**Complete test rows**

| Row | NLL | ES | VS | DepErr | Cov90 | LogVol90 | Cov90 Maha | WSC90 | train s |
|---|---|---|---|---|---|---|---|---|---|
| `embed_JointRegressor_auto` | -0.498 ± 0.060 | 0.561 ± 0.006 | 0.681 ± 0.018 | 0.176 ± 0.045 | 0.902 ± 0.006 | -0.173 ± 0.058 | 0.896 ± 0.003 | 0.883 ± 0.007 | 1430 ± 77 |
| `embed_JointRegressor_gaussian` | 0.768 ± 0.155 | 0.613 ± 0.013 | 0.760 ± 0.025 | 0.245 ± 0.087 | 0.889 ± 0.006 | 0.743 ± 0.017 | 0.889 ± 0.006 | 0.913 ± 0.026 | 42 ± 2 |
| `embed_JointRegressor_mixture` | 0.100 ± 0.034 | 0.592 ± 0.009 | 0.728 ± 0.022 | 0.250 ± 0.121 | 0.900 ± 0.002 | 0.528 ± 0.019 | 0.896 ± 0.007 | 0.901 ± 0.029 | 89 ± 6 |
| `embed_JointRegressor_flow` | -0.137 ± 0.099 | 0.586 ± 0.016 | 0.720 ± 0.031 | 0.241 ± 0.076 | 0.902 ± 0.007 | 0.584 ± 0.074 | 0.899 ± 0.001 | 0.867 ± 0.036 | 231 ± 21 |
| `embed_JointRegressor_sklar` | 0.015 ± 0.111 | 0.590 ± 0.011 | 0.727 ± 0.025 | 0.211 ± 0.043 | 0.902 ± 0.010 | 0.737 ± 0.052 | 0.894 ± 0.005 | 0.909 ± 0.028 | 334 ± 4 |
| `embed_JointRegressor_energy` | – | 0.608 ± 0.003 | 0.760 ± 0.015 | 0.576 ± 0.037 | 0.913 ± 0.003 | 2.429 ± 0.021 | 0.903 ± 0.008 | 0.848 ± 0.014 | 37 ± 0 |
| `embed_QuantileGaussianCopula` | 0.813 ± 0.101 | 0.590 ± 0.015 | 0.727 ± 0.028 | 0.212 ± 0.034 | 0.904 ± 0.003 | 1.521 ± 0.057 | 0.897 ± 0.015 | 0.879 ± 0.024 | 40 ± 1 |
| `embed_QuantileIndependent` | 0.887 ± 0.102 | 0.590 ± 0.015 | 0.727 ± 0.028 | 0.610 ± 0.047 | 0.905 ± 0.009 | 1.547 ± 0.184 | 0.903 ± 0.014 | 0.880 ± 0.041 | 40 ± 1 |
| `embed_JointRegressor_interest` | – | – | – | – | – | – | – | – | 1106 ± 11 |
| `cnn_Gaussian` | -2.542 ± 1.279 | 2.243 ± 0.957 | 21.928 ± 9.294 | 0.655 ± 0.213 | 0.895 ± 0.014 | -2.388 ± 1.382 | 0.895 ± 0.014 | 0.862 ± 0.002 | 235 ± 101 |
| `cnn_Flow` | -4.566 ± 0.696 | 0.266 ± 0.022 | 0.238 ± 0.028 | 0.310 ± 0.062 | 0.885 ± 0.006 | -4.401 ± 0.656 | 0.891 ± 0.007 | 0.885 ± 0.020 | 729 ± 198 |
| `cnn_CopulaSpline` | -3.883 ± 1.138 | 0.302 ± 0.045 | 0.279 ± 0.055 | 0.408 ± 0.059 | 0.895 ± 0.007 | -3.521 ± 1.172 | 0.901 ± 0.013 | 0.855 ± 0.023 | 377 ± 253 |
| `cnn_Quantile` | -2.732 ± 0.234 | 0.293 ± 0.012 | 0.262 ± 0.030 | 0.180 ± 0.017 | 0.896 ± 0.002 | -2.815 ± 0.387 | 0.907 ± 0.008 | 0.860 ± 0.013 | 238 ± 55 |
| `cnn_QuantileIndependent` | -2.664 ± 0.211 | 0.293 ± 0.012 | 0.262 ± 0.030 | 0.464 ± 0.031 | 0.898 ± 0.006 | -2.727 ± 0.383 | 0.908 ± 0.007 | 0.872 ± 0.012 | 238 ± 55 |
| `baseline_UnconditionalGaussian` | 6.021 ± 0.029 | 1.377 ± 0.002 | 1.933 ± 0.027 | 0.155 ± 0.032 | 0.926 ± 0.003 | 6.651 ± 0.002 | 0.926 ± 0.003 | 0.815 ± 0.010 | 0 ± 0 |

**Targets of interest**

| Row | NLL_interest | Cov90 | LogVol90 | ProjCov90 | ProjLogVol90 | own region |
|---|---|---|---|---|---|---|
| `embed_JointRegressor_auto` | – | 0.925 ± 0.004 | -0.384 ± 0.023 | 0.995 ± 0.001 | 0.003 ± 0.040 | 0.915 ± 0.005 |
| `embed_JointRegressor_gaussian` | -0.315 ± 0.075 | 0.909 ± 0.008 | -0.654 ± 0.029 | 0.993 ± 0.003 | 0.114 ± 0.149 | 0.909 ± 0.004 |
| `embed_JointRegressor_mixture` | -0.449 ± 0.012 | 0.905 ± 0.009 | -0.673 ± 0.031 | 0.995 ± 0.001 | 0.164 ± 0.046 | 0.901 ± 0.006 |
| `embed_JointRegressor_flow` | – | 0.922 ± 0.005 | -0.349 ± 0.028 | 0.992 ± 0.001 | 0.037 ± 0.043 | 0.915 ± 0.011 |
| `embed_JointRegressor_sklar` | -0.508 ± 0.028 | 0.907 ± 0.004 | -0.693 ± 0.016 | 0.995 ± 0.001 | 0.120 ± 0.047 | 0.906 ± 0.006 |
| `embed_JointRegressor_energy` | – | 0.911 ± 0.004 | -0.257 ± 0.022 | 0.997 ± 0.000 | 0.679 ± 0.079 | 0.905 ± 0.001 |
| `embed_QuantileGaussianCopula` | -0.098 ± 0.033 | 0.906 ± 0.007 | -0.540 ± 0.076 | 0.994 ± 0.002 | 0.228 ± 0.036 | – |
| `embed_QuantileIndependent` | -0.098 ± 0.033 | 0.906 ± 0.007 | -0.540 ± 0.076 | 0.994 ± 0.002 | 0.233 ± 0.033 | – |
| `embed_JointRegressor_interest` | -0.592 ± 0.026 | 0.908 ± 0.005 | -0.800 ± 0.019 | – | – | 0.909 ± 0.013 |
| `cnn_Gaussian` | -0.556 ± 0.240 | 0.905 ± 0.001 | -0.859 ± 0.244 | 0.994 ± 0.002 | -0.160 ± 0.299 | – |
| `cnn_Flow` | – | 0.910 ± 0.013 | -0.882 ± 0.132 | 0.983 ± 0.005 | -0.524 ± 0.120 | – |
| `cnn_CopulaSpline` | -0.804 ± 0.077 | 0.889 ± 0.030 | -1.069 ± 0.173 | 0.991 ± 0.004 | -0.347 ± 0.177 | – |
| `cnn_Quantile` | -0.485 ± 0.134 | 0.895 ± 0.007 | -0.999 ± 0.022 | 0.990 ± 0.001 | -0.298 ± 0.041 | – |
| `cnn_QuantileIndependent` | -0.485 ± 0.134 | 0.895 ± 0.007 | -0.999 ± 0.022 | 0.990 ± 0.001 | -0.289 ± 0.045 | – |
| `baseline_UnconditionalGaussian` | 1.354 ± 0.011 | 0.926 ± 0.001 | 0.970 ± 0.001 | 0.983 ± 0.002 | 1.871 ± 0.000 | – |

## 5. What failed along the way, and what was changed

Every failure below is fixed in the harness except the last, which is in the library.

1. **`cnn_Gaussian` crashed on CAMELS** (trial run `_1009`) with "total covariance is not
   numerically positive definite".
   - Cause: the masked Gaussian density re-factorises L Lᵀ, which fails in float32 once
     the predicted correlations approach ±1.
   - Fix: the head's loss and predictive are now float64 (`22e00af`).
2. **The Galaxy Zoo baseline was broken** (run `_1343`): NLL ≈ 37,862, and masked
   coverage 1.000 with infinite volume.
   - Cause: its pairwise-complete covariance, with eigenvalues clipped at 1e-6, had a
     near-singular direction.
   - Fix: it is now the EM maximum-likelihood Gaussian (`4327e4b`). EM stops at its
     200-iteration cap at tolerance 1e-8; the estimates are stable to about 1e-6.
3. **CAMELS early stopping leaked** (runs `_1057`, `_1352`).
   - Cause: the CNN's early-stopping split was by map, so validation maps shared their
     targets with training maps.
   - Fix: it is now by simulation (`4327e4b`).
   - Effect on the CNN rows, leaky split → honest split:

     | Row | NLL before | NLL after |
     |---|---|---|
     | `cnn_Flow` | 5.43 ± 0.38 | 6.47 ± 0.35 |
     | `cnn_CopulaSpline` | 6.81 ± 1.20 | 5.89 ± 0.44 |
     | `cnn_Gaussian` | 7.60 ± 1.92 | 7.74 ± 1.33 |

   - Not fixed: `JointRegressor`'s and `QuantileNetworkEngine`'s internal holdouts still
     split maps, because neither takes groups (section 6).
4. **The first staging attempt broke at about 3 GB.** curl's own `--retry` restarted the
   27.8 GB Zenodo transfer from zero. The staging script now resumes with `-C -` in an
   outer loop and checks the expected size, then the md5.
5. **The harness environment has no parquet engine** (gate 1 failed on it). The Galaxy Zoo
   catalogue is now also staged as CSV.
6. **Two library versions.** The library moved from `6dcd066` to `741d1f2` during the work
   (mixture components bounded). Every table here is on `741d1f2`. The `6dcd066` CAMELS run
   (`_1057`) gave the same Route A numbers to within 0.01 nats.
7. **Library issue, not fixed here:** the saturating masked Mahalanobis score (finding 8).

## 6. Caveats

- **No oracle, standardised units.** No published number is directly comparable:
  - the CAMELS paper reports relative errors on Ωm and σ8 from per-field CNNs (about 3–5%);
  - GalaxiesML reports photo-z scatter 0.0167 for a CNN on images and photometry.
  This suite scores distributions over every target, so it does not compute those point
  metrics.
- **CAMELS training rows are near-duplicates.** Route A's estimator rows hold out maps,
  not simulations, for early stopping, stacking and recalibration. Those holdouts are
  near-copies of training rows, which makes the estimator's internal choices optimistic.
  The suite's own conformal regions are calibrated on separate simulations and are
  unaffected.
- **Galaxy Zoo vote fractions** are bounded in [0, 1] and often exactly 0 or 1. Every head
  here is continuous, so its density at those values is not a density of the truth. The
  complete-row metrics describe the galaxies with every question asked: 26% of rows,
  selected by the answers.
- **Route B is not tuned.** One architecture (ResNet18 from scratch), one learning rate,
  no schedule, early stopping after 9–30 epochs. Its seed spread is large (finding 9). The
  CAMELS paper tuned each network with 50 or more Optuna trials.
- **One backbone for Route A.** Route A uses one general-purpose frozen backbone. A
  domain backbone (for example Zoobot) would be stronger on Galaxy Zoo, but Zoobot was
  trained on these labels, so it would leak.
- **Masked Density and MaxResidual volumes.** These regions' log-volumes (in the artifacts,
  not in the tables) are not meaningful: their thresholds hold only for rows scored with
  their own mask. Since library `5be8416` those regions refuse complete-row uses, so a
  re-run reports `None` for `LogVolume90Masked_Density` and `LogVolume90Masked_MaxResidual`.
  No number in this report depends on them.
- **Seeds do not move the test split.** The spread in the tables is from calibration rows,
  initialisation and Monte Carlo draws.

## 7. Against the recent literature

| Paper | What the suite has | What it lacks |
|---|---|---|
| Minimax multi-target CP, arXiv 2511.13533 (MRI) | Max-residual and per-target-quantile regions (`MaxResidualScore`) | Per-target coverage columns |
| Landmark CP, arXiv 2503.14106 | Ellipsoidal (`MahalanobisScore`) and max-nonconformity regions, region volume | Regression-as-classification M-R2CCP |
| Dheur et al., ICML 2025, arXiv 2501.10533 | HPD / C-HDR (`HPDScore`), PCP (`SampleBallScore`), L-CP (`LatentScore`), worst-slab coverage | CopulaCPTS, C-PCP |
| Braun et al., arXiv 2507.20941 | Mahalanobis regions with missing outputs, coverage by mask pattern | Learned local covariance as a separate baseline |
| OT-CP, arXiv 2501.18991 / 2502.03609 | – | Not in `torchregress.joint`; not run |
| Ziel and Berk, arXiv 2101.12693 | Energy and variogram scores reported side by side | – |

## 8. Reproduce

```bash
scripts/canfar_launch_release.sh stage_images
RELEASE_STATE=/tmp/imgjoint RUN_GROUPS=image IMG_REPLICAS=3 SEEDS=0,1,2 JOB_FILTER='^image_joint ' scripts/canfar_launch_release.sh launch
pixi run python tools/run_all.py --suites image_joint --datasets image_joint_toy --smoke
```

The first command stages the data, once. The second runs the three sets for three seeds;
`RELEASE_STATE` keeps this run's launcher state apart from `.release_run`. The third is a
local smoke run on the in-suite toy images.

The tables were aggregated from the nine artifacts listed at the top: mean and sample
standard deviation per (dataset, row, metric) over seeds.

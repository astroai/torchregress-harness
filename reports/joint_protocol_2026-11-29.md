# Joint multi-target regression over ten splits, with tests (2026-11-29)

Suites `joint_regression` and `density_parity`, ten repeated splits each, on CANFAR.
Baseline: library `torchregress` at `6daf44f`; harness at `6c107e6` (synthetic designs,
`joint_nuisance_d32`, `density_parity`) and `2711609` (`joint_regression` real sets, which
need the split-seed fix of that commit; nothing else differs between the two harness
commits). Changes measured against the baseline on the same splits: library `381fa09`.

**Read this first.**

- Every number here is a mean over ten splits with its standard error, and every
  comparison is a paired test on those splits (section 1). This replaces the one- and
  three-seed tables of `joint_multitarget_2026-11-26.md` for ranking; that report stays the
  record of how the estimator got here.
- All the data sets in this report are development data: they were looked at while the
  estimator was built, and its defaults were tuned on them. The held-out evaluation
  (the 13 data sets of Dheur et al.) comes later; until then "best" means "best on the
  development sets".
- `joint_regression` scores at most 1,000 test rows per job (`JOINT_MAX_TEST=1000`).
- `density_parity` standardises the targets per dimension (log scores in standardised
  units); `joint_regression` reports data units. A log score in one suite is not
  comparable with the other.

## 1. Protocol

**Splits.** `tools/run_all.py --vary-split --seed k`, `k = 0, ..., 9`. For a registry
data set the train/test split follows the seed (the loader's `seed`; before harness
`2711609`, `joint_regression` loaded its real sets on the loader's fixed split, so its
seeds varied only the inner carving and the training). For a suite-drawn design
(`joint_*`) each seed draws a fresh training and test sample from the same truth, so the
splits are independent.

**Rows.** Every row of `joint_regression` except the four `tr_JointRegressor_loc_*` rows
(an option measured in the earlier report, section 4.7) and the four `recal_*` rows (a
deliberately broken head, an experiment rather than a method); every row of
`density_parity`. The 1M-row `synthetic_multitarget_big` set is not repeated (section 5).

**Statistics** (`tools/protocol_stats.py`, harness `d27c4b4`).

- Per data set and score: the mean over splits and its standard error.
- Each method against the best one on that data set: a paired t-test on the per-split
  differences. Suite-drawn designs have independent splits (plain paired test).
  Resampled splits share training rows, which makes the plain test anti-conservative;
  the variance is inflated by Nadeau and Bengio's correction,
  $(1/J + n_\text{test}/n_\text{train})\, s^2$ (Machine Learning 52, 2003), with
  $n_\text{test}/n_\text{train}$ from the rows. p-values are Holm-adjusted over the methods
  of one data set and score. "Not worse" means best, or not significantly worse at 5%.
- Across data sets: the Friedman test on the per-data-set ranks (and its Iman-Davenport F
  form), the Nemenyi critical difference with critical-difference diagrams (Demšar, JMLR
  7, 2006), and, because mean-rank post-hoc tests depend on which other methods are in the
  comparison, a Wilcoxon signed-rank test of each method against the top-ranked one on
  the per-data-set means, Holm-adjusted (Benavoli, Corani and Mangili, JMLR 17, 2016).
  Only methods present on every data set are ranked; the others are listed.
- Why not Diebold-Mariano per data set: it assumes one test set; with ten overlapping
  splits the split is the unit, and the corrected paired test above is the standard test
  for repeated random splits.

## 2. Baseline (library `6daf44f`)

Ten splits on every data set of both suites; full tables (every method, data set and
score, with the paired tests) in
[`joint_protocol_2026-11-29/baseline_joint_regression.md`](joint_protocol_2026-11-29/baseline_joint_regression.md)
and [`baseline_density_parity.md`](joint_protocol_2026-11-29/baseline_density_parity.md).

**`joint_regression`** (10 data sets: six suite-drawn designs and `mt_enb`, `mt_jura`,
`mt_rf1`, `mt_scm20d`; 20 to 23 methods ranked). The out-of-the-box estimator
`JointRegressor()` (`tr_JointRegressor_auto`) has the best mean rank on NLL, the
variogram score and CRPS, and the second best on the energy score:

| Score | First (mean rank, best on, not worse on) | Second | Others vs the first (Wilcoxon-Holm) |
|:--|:--|:--|:--|
| NLL | `JointRegressor()` 1.50, 5, 7/10 | `adapter_DensityEnsemble` 1.90, 4, 6/10 (p 0.92) | all others p = 0.037 |
| ES | `adapter_DensityEnsemble` 2.90, 3, 7/10 | `JointRegressor()` 3.10, 4, 8/10 (p 0.84) | `engression` 6.80 (p 0.84) |
| VS | `JointRegressor()` 2.60, 4, 9/10 | `adapter_DensityEnsemble` 3.30, 4, 8/10 (p 0.76) | `engression` 6.10 (p 0.76) |
| CRPS | `JointRegressor()` 3.10, 4, 9/10 | `adapter_DensityEnsemble` 3.20, 3, 7/10 (p 0.97) | `engression` 6.60 (p 0.97) |

`DensityEnsemble` (a deep ensemble of density heads through the joint adapter) is the
only method the default cannot be told apart from on any score; every single head
(`gaussian`, `mixture`, `flow`, `sklar`) and every rung of the dependence ladder is
significantly behind it on NLL. `ngboost_MVN` and the cross-fitted `cv5` row do not run
on every data set and are not ranked.

**`density_parity`** (6 real data sets, standardised targets; 15 or 16 methods).
`JointRegressor()` ranks first on every score (NLL 1.17, best on 5 and not worse on 6
of 6; ES 1.17; VS 1.40 on the 5 sets with two or more targets; CRPS 1.17). The next are
`torchregress_NSF` and `torchregress_BPF` on NLL (3.50, 4.00) and `torchregress_BPF` and
`pzflow_NSF` on the sample scores. With six data sets the Wilcoxon test against the top
cannot reach 5% (smallest p 0.44): the ranking is consistent, not yet significant across
data sets.

One split dominates the `mt_rf1` NLL of the default: split 5 scores 21.57 nats against
6.04 to 8.46 on the other nine (a few test rows far in the tails). It motivated A8
(section 3).

## 3. Changes measured on the same splits

Paired by split with `tools/paired_change.py`: mean of (after - before) over the shared
seeds, its standard error (Nadeau-Bengio corrected on resampled splits) and the t-test
p-value; negative is better. Rows: `tr_JointRegressor_{auto,sklar,cv5}` in
`joint_regression`, `torchregress_JointRegressor` in `density_parity`. Tables:
[`a6_vs_baseline.md`](joint_protocol_2026-11-29/a6_vs_baseline.md),
[`a8_vs_a6.md`](joint_protocol_2026-11-29/a8_vs_a6.md),
[`a8_vs_baseline.md`](joint_protocol_2026-11-29/a8_vs_baseline.md).

### 3.1 A6, A3 and S1 (library `381fa09`): adopted

A6 adds a one-component marginal engine to the Sklar route's candidates; A3 scores
missing targets on the chi-square log survival function; S1 removes host syncs (no change
on CPU). The after-runs (`release_20261129_0031..0038`) completed splits 0 to 4 on every
set, all ten on six of the sixteen (`density_parity` `mt_enb` and `mt_rf1`;
`joint_regression` `mt_rf1`, `joint_missing`, `joint_nongauss`, `joint_nuisance_d32`) and
eight on `joint_regression` `mt_scm20d`; the comparison uses the shared splits.

| Data set | Row | Splits | NLL | ES | VS | CRPS |
|:--|:--|--:|--:|--:|--:|--:|
| `joint_nuisance_d32` | Sklar | 10 | -5.84 ± 0.65 * | -0.039 ± 0.006 * | -1.0 ± 0.18 * | -0.0059 ± 0.0009 * |
| `joint_nuisance_d32` | default | 10 | -0.169 ± 0.020 * | -0.0014 ± 0.0022 | -0.025 ± 0.063 | -0.0002 ± 0.0003 |
| `joint_nuisance_d8` | Sklar | 5 | -0.89 ± 0.17 * | -0.017 ± 0.005 * | -0.060 ± 0.016 * | -0.0055 ± 0.0012 * |
| `joint_missing` | Sklar | 10 | -0.093 ± 0.028 * | -0.0035 ± 0.0010 * | -0.0008 ± 0.0009 | -0.0019 ± 0.0004 * |
| `joint_gauss_xcorr` | Sklar | 5 | -0.088 ± 0.007 * | -0.0020 ± 0.0009 | -0.0014 ± 0.0011 | -0.0014 ± 0.0004 * |

(* p < 0.05.) Every other row is identical to the baseline or differs by less than its
standard error; no score worsens anywhere. Adopted (already on `main`).

### 3.2 A8, a defensive component (library `75cc8cf`): adopted

`JointRegressor(defensive=1e-3)` for `method="auto"`: the stacked predictive becomes
`(1 - eps) p + eps q`, with `q` independent Student-t distributions (3 degrees of
freedom) per target at the training median, scale 3 normalised MADs. Paired
against the A6 after-runs (which differ from it on CPU only by A8) on their shared
splits, and against the baseline on all ten (`release_20261129_0123..0130`).

- **What it fixes.** `mt_rf1` split 5 goes from 21.57 to 6.12 nats; the other nine splits
  change by +0.001 each (mean -1.54 ± 2.7 over ten splits: one split carries it).
  `joint_heavy_tail`: better on every split, -0.028 ± 0.007 nats (p 0.003).
  `mt_scm20d`: -0.013 ± 0.006 (p 0.07).
- **What it costs.** Wherever the tails are not hit, NLL rises by log(1/(1 - eps)) =
  0.0010 nats, almost without spread: +0.00097 ± 0.000008 on `joint_missing`, +0.0010 on
  `joint_nuisance_d8` and `d32`, +0.00093 on `mt_enb`, +0.00099 on `density_parity`
  `mt_rf1`. The sample scores move within their errors, except the energy score on
  `joint_nongauss`, +0.86 ± 0.41 (p 0.06) on a level of about 850 (0.1%), from draws of
  the broad component.
- **Against the adoption rule** (section 3 of the plan: no primary score worse by more
  than twice its paired SE on any development set) A8 fails, on the constant 0.001-nat
  term and on the `joint_nongauss` energy score at 2.1 SE.
- **Decision (2026-11-30, maintainer): adopted**, the constant cost accepted as the price
  of a bounded tail (library `7e820f5`).

## 4. Tried and rejected

- **Racing the dependence rungs on a subsample** (plan item S2). Above 200,000 complete
  training rows, fit the conditional copula, mixture and flow rungs on 100,000 rows,
  refit on all rows only the chosen rung and those that scored at least as well. On a
  3,000-row design with $x$-dependent correlation ($\rho = \tanh(2 x_1)$), racing on 500 of
  2,250 rows dropped the conditional Gaussian copula (subsample log score -2.573 against
  the mixture rung's -2.102), which is the best rung on all rows (-1.989 against -2.011).
  Rung rankings change with the number of rows (as the flow rung's learning curve at a
  million rows already showed: 2.59, 2.19 and 1.98 nats at 25,000, 100,000 and 400,000
  rows), and the saving would have been at most about 12% of a million-row fit. Not
  adopted; no code kept.

## 5. Training speed on accelerators (library `152095f`)

Small networks are launch-bound on a GPU. On a CANFAR H100 NVL MIG `1g.12gb` slice (a
seventh of the card), a Gaussian head's training step took 5.4 ms, of which the GPU
worked 0.4 ms: the profiler counted 3.3 ms of host time per step for 62 kernel launches
(forward 0.30 ms, forward and backward 4.11 ms, with clipping 4.20 ms). Captured as a CUDA
graph, the same step took 0.41 ms. Removing the two host synchronisations per step (a
device-side batch order and the fused optimiser's `found_inf` flag) helped little on
CUDA (5.54 to 5.28 ms per step) but much on Apple's MPS (1.87 to 0.69 ms at batch 256,
4.92 to 1.21 at 4,096).

`JointRegressor(method)` on 100,000 rows (20 features, 6 targets), one copy, at most 40
epochs, on that slice; every training call is captured after three warm-up steps, and
each pair has the same validation and test log scores:

| Head | eager | CUDA graphs | speed-up | ms per step |
|:--|--:|--:|--:|:--|
| Gaussian | 73.7 s | 2.4 s | 31x | 7.63 -> 0.25 |
| mixture | 76.7 s | 5.4 s | 14x | 12.46 -> 0.88 |
| flow | 336.6 s | 16.7 s | 20x | 37.05 -> 1.84 |
| Sklar (engines and rungs, 9 training calls) | 458.2 s | 18.3 s | 25x | 11.19 -> 0.45 |
| energy | 59.0 s | 3.6 s | 16x | 5.59 -> 0.35 |

To be captured, the losses had to stop copying constants from the host inside a step
(the MDN's triangular indices and diagonal positions, its spread bound, the Student-t
mixture's degrees of freedom, the quantile engine's levels, an identity in the
conditional copula rung). The Gaussian head with missing targets keeps a validation read
and a jitter retry in its factorisation and trains eagerly.

**A million rows.** `JointRegressor(n_members=3, device="cuda")` on 10^6 rows of
`synthetic_multitarget_big` (20 features, 6 targets), library `0c14146` (CUDA graphs) on
the same slice: fit 3,972 s, peak GPU memory 2.39 GB; log densities of 100,000 test rows
in 1.0 s, test NLL 6.813 ± 0.012. The stack chose the flow head (weight 0.83) and the
Sklar route (0.17; mixture marginals, flow dependence rung).

**Ten million rows** ran out of memory on the 12 GB slice (`lbig10m-20261129`): the Sklar
route computed the normal scores of a whole cross-fitting fold (2 x 10^6 rows) at once.
Library `439889b` scores the engines in chunks of 65,536 rows. The re-run
(`lbig10m-a8-20261130`, library `7e820f5` with the A8 defensive component, same slice)
finished: fit 35,025 s (9.7 h, 8.8x the million-row fit for 10x the rows), peak GPU
memory 8.39 GB; log densities of 100,000 test rows in 1.0 s, test NLL 6.729 ± 0.011
(0.084 better than at 10^6). The stack again chose the flow head (weight 0.79) and the
Sklar route (0.21; mixture marginals, flow dependence rung); validation log scores
-6.750 (flow), -6.843 (Sklar), -7.056 (mixture), -8.591 (Gaussian). No warnings. The
caching allocator logged one failed 1.1 GB allocation and recovered.

## 6. Reproduce

Runs (results under `/arc/projects/astroai/torchregress/harness/runs/<tag>/tabular/`):

| Runs | Library | Harness | What |
|:--|:--|:--|:--|
| `release_20261128_2322`, `_2323` (seeds 0-4, 5-9) | `6daf44f` | `6c107e6` | `density_parity` (6 sets) and the five small `joint_*` designs |
| `release_20261128_2325..2329` (seed pairs) | `6daf44f` | `6c107e6` | `joint_nuisance_d32` |
| `release_20261128_2342`, `_2344` (seeds 0-4, 5-9) | `6daf44f` | `2711609` | `joint_regression` on `mt_enb`, `mt_jura`, `mt_rf1` |
| `release_20261128_2345..2349` (seed pairs) | `6daf44f` | `2711609` | `joint_regression` on `mt_scm20d` |
| `release_20261129_0031..0038` | `381fa09` | `d27c4b4` | A6 after-runs, same sets and seeds |
| `release_20261129_0123..0130` | `75cc8cf` | `8a5d402` | A8 runs, same sets and seeds |

Every job: `VARY_SPLIT=1 JOINT_MAX_TEST=1000` and
`JOINT_METHODS=<oracle_truth, tr_JointRegressor_*, ladder_*, adapter_*, baselines>`
(the list is in the research repository's run ledger). Statistics:

```bash
# one directory per arm, the per-seed JSON of all its runs together
python tools/protocol_stats.py BASE/ --suite joint_regression --md-out baseline_joint_regression.md
python tools/protocol_stats.py BASE/ --suite density_parity --md-out baseline_density_parity.md
python tools/paired_change.py BASE/ A6/ --methods tr_JointRegressor_auto tr_JointRegressor_sklar \
    tr_JointRegressor_cv5 torchregress_JointRegressor
python tools/paired_change.py A6/ A8/ --methods ...   # and BASE/ A8/
```

Scale probe (section 5): `pixi run -e gpu python tools/fit_big.py 1e6 3 fit_1m.json`.

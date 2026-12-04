"""Joint multi-target predictive distributions: ``torchregress.joint`` against an oracle.

Benchmarks the ``torchregress.joint`` package end to end: the estimator
``JointRegressor`` (stacked Gaussian / mixture / flow / Sklar heads, per-target
scale recalibration, split conformal regions), the Sklar dependence ladder on
shared marginals, the marginal adapters, the three post-hoc recalibrators, the
six conformity scores of ``JointConformal`` and the calibration diagnostics,
on designs whose true conditional density is known, so that every number has
an exact reference, plus real multi-target sets without one.

Designs (generated in-suite from ``config.seed``; 6 standard-normal features,
nonlinear mean, x-dependent scale; train / recalibration / calibration / test
= 4000 / 1000 / 1000 / 2000 rows in full mode):

* ``joint_gauss_xcorr`` -- d = 3, Gaussian, covariance ``L(x) D(x)^2 L(x)^T``
  with unit lower-triangular ``L`` whose entries depend on ``x`` (the
  correlations range over about (-0.7, 0.7)).
* ``joint_nongauss`` -- d = 3, banana dependence in score space,
  ``z2 = u2 + b(x)(u1^2 - 1)``, ``z3 = u3 + 0.7 u1 u2`` with ``u ~ N(0, I)``,
  pushed through skewed sinh-arcsinh marginals; targets are reported in
  unstandardised units (``1000 y + 5000``) to show that units do not matter
  (``NLLGapToOracle`` is invariant to that change of units).
* ``joint_heavy_tail`` -- d = 4, multivariate Student-t noise (3 degrees of
  freedom) with a fixed correlation and x-dependent scale.
* ``joint_nuisance_d8`` / ``joint_nuisance_d32`` -- 2 targets of interest plus
  6 / 30 nuisance targets sharing a 2-factor structure (Gaussian), so that
  marginalising the nuisances is scored against the exact marginal of the two
  targets of interest.
* ``joint_missing`` -- ``joint_gauss_xcorr`` with 25% of the target entries
  missing completely at random (train, recalibration, calibration and test).
  Test-set densities and draws are scored on the complete truth; regions with
  a mask-aware score are calibrated and evaluated on the observed entries.

Real multi-target sets (no oracle): ``mt_enb``, ``mt_jura``, ``mt_rf1``,
``mt_scm20d`` (OpenML copies of MULAN; at most 1000 test rows).  The
calibration and recalibration splits are carved from the training split; the
outer train/test split follows the seed under ``run_all.py --vary-split``
(repeated random splits) and is the loader's fixed default otherwise.

Rows (same training budget for every trained row: the estimator defaults,
hidden (128, 128), at most 300 epochs, patience 30, batch 256; on a training split
of fewer than 2,048 rows the batch is halved until an epoch has at least 8 steps,
down to 16, for every trained row -- ``small_data_batch``, the floor that
``JointRegressor(batch_size="auto")`` applies):

* ``tr_JointRegressor_{auto,gaussian,mixture,flow,sklar,energy}`` -- the estimator
  with each method; Notes carry the members, stacking weights, validation log
  scores, dependence table, chosen rung and recalibration factors.  ``energy``
  is the energy-score (engression-style) head: draws only, so it has no NLL or
  HPD columns and its region is a sample-ball region; the ``engression`` row
  is the official package on the same data.  ``cv5`` is ``JointRegressor(cv=5)``:
  five fold models, out-of-fold stacking and recalibration and a
  ``CrossConformalRegion`` (every row trains four models and calibrates the
  fifth); it runs on training sets of at most 1,000 rows and is skipped above.
* ``tr_JointRegressor_loc_{auto,gaussian,flow,sklar}`` -- the same estimator with
  ``location="mse"``: five cross-fitted squared-error networks give a point
  prediction and the head models the residuals.  Each row is to be read against
  the row of the same method without the prefix (same split, seed and budget).
* ``ladder_{Independence,AffineIndependence,SchaakeShuffle,GaussianCopula,
  AffineGaussianCopula,ConditionalGaussianCopula,MixtureDependence,
  FlowDependence,VineCopula}`` (the
  affine rungs also fit a location and scale of each normal score) -- one ``QuantileNetworkEngine``
  fitted once (standardised targets, as ``JointRegressor`` does), out-of-fold
  normal scores over 3 folds, then one row per dependence rung joined to the
  same marginals by ``SklarJoint``; the rung picked by ``select_dependence``
  on a 15% validation split is recorded in ``ChosenRung`` and Notes.  This
  answers "how much does modelling dependence add over independent
  marginals, and which is the cheapest rung that captures it".
  ``VineCopula`` is a comparator from the statistics literature, not a library
  rung: a regular vine of parametric pair copulas (pyvinecopulib, families chosen
  by AIC; ``suites/tabular/_vine.py``), unconditional, fitted on the same scores
  and left out of ``select_dependence``.
* ``adapter_{Gaussian,Binned,Sample}Marginals`` -- the same quantile-network
  marginals re-expressed by each adapter (Gaussian from the 16/50/84%
  quantiles, bins on the quantile knots, 200 inverse-CDF draws) with the
  ladder's ``GaussianCopula``; ``ladder_GaussianCopula`` is the
  ``QuantileMarginals`` reference.
* ``adapter_MixtureMarginals`` -- ``MixtureNetworkEngine`` marginals (per-target
  Gaussian mixtures trained by likelihood) on the same rows and budget, with
  the ladder's ``GaussianCopula``: the other built-in marginal engine.  The
  ``tr_JointRegressor_{sklar,auto}`` rows record which engine their held-out
  marginal score chose (``MarginalEngine``, ``MarginalScores``).
* ``adapter_DensityEnsemble`` -- the bridge from the library's density heads:
  an ``ensemble.DensityEnsemble`` of 3 conditional spline flows (MLP encoder,
  3 NSF transforms, independent seeds, the same budget), mixture weights
  fitted on the recalibration split, wrapped by ``ConditionalModelJoint``
  (density and draws, no latent map, marginals by sampling).
* ``adapter_CopulaSpline`` -- ``models.GaussianCopulaSplineHead`` (width 128,
  8 bins) on an MLP encoder, trained by its exact masked NLL on every training
  row (missing targets integrated out), same budget; predictive through
  ``as_joint`` (``CopulaSplineJoint``: density, exact masks and marginals,
  latent map).
* ``region_SLS`` -- a region method, not a density: ``SLSLoss`` (the
  ``multivariate_intervals`` recipe: K = 1 full frontier, 4 flow transforms,
  warmup 50, early stopping on held-out region coverage with that suite's
  patience) on the standardised complete training rows, ``SLSConformal`` on
  the complete calibration rows, region through ``as_joint`` (``SLSRegion``).
  Reports ``Coverage90_SLS``, the exact ``LogVolume90_SLS`` (data units),
  ``WorstSlabCoverage90`` and ``CondCoverageGap`` next to the conformal
  scores of the other rows.
* ``recal_{None,Scale,Latent,Marginal}`` -- a Gaussian head
  (``JointRegressor(method="gaussian", recalibrate=False)``) made
  over-confident by shrinking its covariance by 4, then recalibrated on the
  recalibration split by ``ScaleRecalibrator(objective="nll")``,
  ``LatentRecalibrator`` and ``MarginalRecalibrator``.
* ``oracle_truth`` (reference) -- the true conditional density.
* ``baseline_UnconditionalGaussian`` (reference) -- one Gaussian fitted to
  the training targets, ignoring ``x``.
* ``ngboost_MVN`` (ngboost, ``NGBRegressor(Dist=MultivariateNormal(d))``, 500
  trees; skipped above d = 16), ``engression`` (engression, multivariate
  draws, 300 epochs) and ``torch_MVN_MLP`` (torch: the hand-written baseline,
  an MLP trained with the ``torch.distributions.MultivariateNormal`` NLL and
  the same budget; its predictive goes through ``as_joint``).  External
  packages are imported inside the row: when one
  is absent the row reads ``failed: ModuleNotFoundError``.
* ``check_WeightedGroupConformal`` (synthetic designs) -- the unconditional
  Gaussian (whose miscoverage varies with ``x``) under a known covariate
  shift of the first feature by +0.75: Mahalanobis regions calibrated without
  and with the likelihood-ratio ``weights``, and Mondrian regions with
  ``groups`` = sign of the first feature.

Metrics (held-out test set):

* densities: ``NLL`` and ``NLLSE``; ``NLLGapToOracle`` and ``NLLGapSE``
  (paired per-row differences);
* from ``NDraws`` draws per row (200, 100 above d = 16, 50 in smoke): energy
  score ``ES``, variogram score ``VS`` (p = 0.5), mean marginal ``CRPS`` (all
  from ``density_parity._scores``), ``DependenceErr`` (``dependence_error``
  Frobenius distance), ``PreRankMinHolmP`` / ``PreRankMin`` (smallest
  Holm-adjusted ``prerank_histograms`` p-value and its pre-rank);
* calibration: ``HPD_KS_p`` (``hpd_calibration`` of ``hpd_level``),
  ``LatentCalErr`` (``latent_calibration_error``), ``NEES`` / ``NEESVerdict``
  (``nees_consistency``, Gaussian heads);
* regions at 90%, calibrated on the calibration split and evaluated on test,
  for each applicable score (``Latent``, ``HPD``, ``Density``,
  ``Mahalanobis``, ``MaxResidual``, ``SampleBall``):
  ``Coverage90_<score>``, ``LogVolume90_<score>`` (mean log-volume) and
  ``LogVolume90SE_<score>`` (Monte Carlo standard error of that mean); for the
  default score (as ``JointRegressor`` picks it) ``WorstSlabCoverage90``
  (``worst_slab_coverage``) and ``CondCoverageGap`` (``conditional_coverage_gap``,
  Brier ERT); on ``joint_missing`` also ``CoverageByMask*``
  (``coverage_by_mask``); estimator rows add ``RegionCoverage90`` from their
  own ``region``;
* nuisance designs: ``NLL_interest`` from ``predictive.marginal([0, 1])``,
  ``NLL_interest_masked`` from ``log_prob(mask=...)``, both with gaps to the
  exact marginal; ``Coverage90_interest`` / ``LogVolume90_interest`` (default
  score on the marginal) against ``ProjCoverage90_interest`` /
  ``ProjLogVolume90_interest`` (projection of the joint Mahalanobis region,
  closed form); ``NLLCond_interest`` through ``GaussianJoint.condition`` on
  the nuisances for Gaussian heads; estimator rows add
  ``RegionCoverage90_interest`` from ``region(interest=[0, 1])``;
* ``train_s``, ``eval_s``.

Job splitting (full-size runs): ``TORCHREGRESS_JOINT_METHODS`` restricts the rows
to a comma-separated list of methods or to the groups ``flow`` (the
flow-sampled rows ``FLOW_SAMPLED``) and ``fast`` (all others);
``TORCHREGRESS_JOINT_MAX_TEST=N`` scores every test metric of the run on the
first ``N`` test rows (recorded as ``TestCap`` in each row).  The oracle density
of the test rows is computed in every run, so ``NLLGapToOracle`` does not need
the ``oracle_truth`` row in the same job.

Caveats:

* Smoke mode trains for at most 3 epochs on 300 rows (250 calibration and 250
  test rows): nothing has converged,
  only the plumbing, the oracle ordering and the conformal guarantee are
  meaningful there.
* The conformal guarantee is marginal; ``Coverage90_*`` should sit within
  binomial noise of 0.9 for every row, a good model or not.  Monte Carlo
  scores (``HPD``, ``SampleBall``) and Monte Carlo moments (``Mahalanobis``,
  ``MaxResidual`` on heads without closed forms) are drawn independently for
  calibration and test rows, which keeps them exchangeable.
* ``LogVolume90`` of the HPD, Density, Latent and SampleBall regions is an
  importance-sampling estimate (256 draws per row, 64 in smoke); a too-narrow
  predictive biases it low.
* On ``joint_missing`` two coverages are reported per score.
  ``Coverage90_<score>`` is calibrated on the complete calibration rows and
  evaluated on the complete test truth (the complete-row guarantee; valid for
  every row's truth under MCAR).  ``Coverage90Masked_<score>`` (mask-aware
  scores only) is calibrated on the observed entries of every calibration row
  and evaluated on the observed test entries (the same-mechanism guarantee);
  ``CoverageByMask*`` refers to it.  ``LogVolume90Masked_<score>`` is reported
  for the Mahalanobis score only: a masked density or max-residual threshold
  depends on how many targets are observed and defines no set of complete rows
  (the library refuses its volume).  Estimator rows report the same pair as
  ``RegionCoverage90`` / ``RegionCoverage90Masked``.  The ladder, adapters and
  baselines train on complete rows only.
* The weighted / Mondrian check row scores the complete targets.
"""

from __future__ import annotations

import copy
import importlib.metadata as md
import math
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, cast

import numpy as np
import torch
from scipy import stats
from torch import Tensor, nn
from torchregress.ensemble import DensityEnsemble
from torchregress.joint import (
    AffineJoint,
    BinnedMarginals,
    ConditionalGaussianCopula,
    ConditionalModelJoint,
    CopulaSplineJoint,
    CrossConformalRegion,
    DensityScore,
    DistributionJoint,
    FlowDependence,
    GaussianCopula,
    GaussianJoint,
    GaussianMarginals,
    HPDScore,
    IndependenceDependence,
    JointConformal,
    JointPredictive,
    JointRegressor,
    LatentRecalibrator,
    LatentScore,
    MahalanobisScore,
    MarginalRecalibrator,
    MaskedMarginalJoint,
    MaxResidualScore,
    MixtureDependence,
    MixtureMarginals,
    MixtureNetworkEngine,
    QuantileMarginals,
    QuantileNetworkEngine,
    SampleBallScore,
    SampleJoint,
    SampleMarginals,
    ScaleRecalibrator,
    SchaakeShuffle,
    SklarJoint,
    SLSRegion,
    as_joint,
    conditional_coverage_gap,
    coverage_by_mask,
    dependence_error,
    hpd_calibration,
    latent_calibration_error,
    nees_consistency,
    prerank_histograms,
    select_dependence,
    worst_slab_coverage,
)
from torchregress.losses import SLSConformal, SLSLoss
from torchregress.losses.nflows import (
    NormalizingFlowLoss,
    create_flow_model,
    recommended_tail_bound,
)
from torchregress.models import GaussianCopulaSplineHead

from harness.core import set_harness_seed
from harness.devices import current_device
from harness.runners import HarnessConfig, HarnessRunner
from suites.tabular._vine import VineDependence
from suites.tabular.density_parity import _scores as draw_scores
from suites.tabular.multivariate_intervals import _MultiOutputMLP, _train_sls_early_stop

N_FEATURES = 6
ALPHA = 0.1
MISSING_FRACTION = 0.25
SHRINK = 0.25  # covariance factor of the over-confident recalibration base
SHIFT = 0.75  # covariate shift of the first feature in the weighted check
UNITS = (1000.0, 5000.0)  # scale, shift of the unstandardised design
STUDENT_DF = 3.0
INTEREST = (0, 1)
N_FOLDS = 3
LADDER_VAL_FRACTION = 0.15
MAX_REAL_TEST = 1000
NGBOOST_MAX_D = 16
N_ENSEMBLE = 3
_SIZES_FULL = (4000, 1000, 1000, 2000)  # train, recal, cal, test
_SIZES_SMOKE = (300, 200, 250, 250)
_SOURCE = "synthetic joint designs in suites/tabular/joint_regression.py"

REAL_DATASETS = ("mt_enb", "mt_jura", "mt_rf1", "mt_scm20d")


@dataclass(frozen=True)
class Budget:
    """Training budget shared by every trained row."""

    hidden: tuple[int, ...]
    max_epochs: int
    patience: int
    batch_size: int
    lr: float = 2e-3
    weight_decay: float = 1e-5
    rung_epochs: int | None = None  # None: the rungs' own defaults
    n_draws: int = 200
    hpd_samples: int = 256
    ball_samples: int = 64
    volume_samples: int = 256
    slab_directions: int = 1000
    ngboost_trees: int = 500
    engression_epochs: int = 300


def small_data_batch(n_train: int, batch: int = 256) -> int:
    """``batch``, halved while an epoch of ``n_train`` rows has fewer than 8 steps (floor 16).

    Early stopping counts epochs: with 300 training rows and batches of 256 an epoch is
    two steps, and a patience of 30 epochs ends training after 60 steps without progress.
    The rule is the small-data half of ``JointRegressor(batch_size="auto")`` and is
    applied to every trained row, so no row gets more optimiser steps than another.
    """
    while batch > 16 and n_train < 8 * batch:
        batch //= 2
    return batch


def budget_for(cfg: HarnessConfig, n_train: int | None = None) -> Budget:
    """The shared budget; ``n_train`` (rows of the training split) sets the batch size."""
    if cfg.smoke:
        epochs = min(max(int(cfg.epochs), 1), 3)
        return Budget(
            hidden=(32, 32),
            max_epochs=epochs,
            patience=2,
            batch_size=64,
            rung_epochs=epochs,
            n_draws=50,
            hpd_samples=64,
            ball_samples=32,
            volume_samples=64,
            slab_directions=200,
            ngboost_trees=10,
            engression_epochs=epochs,
        )
    batch = 256 if n_train is None else small_data_batch(n_train)
    return Budget(hidden=(128, 128), max_epochs=300, patience=30, batch_size=batch)


# ------------------------------------------------------------------ designs
@dataclass(frozen=True)
class JointDesign:
    """A synthetic conditional distribution with a known density."""

    name: str
    kind: str  # "gauss_xcorr" | "nongauss" | "heavy_tail" | "nuisance"
    d: int
    truth_seed: int
    missing: float = 0.0
    units: tuple[float, float] = (1.0, 0.0)  # targets reported as scale * y + shift


DESIGNS: dict[str, JointDesign] = {
    "joint_gauss_xcorr": JointDesign("joint_gauss_xcorr", "gauss_xcorr", 3, 21),
    "joint_nongauss": JointDesign("joint_nongauss", "nongauss", 3, 22, units=UNITS),
    "joint_heavy_tail": JointDesign("joint_heavy_tail", "heavy_tail", 4, 23),
    "joint_nuisance_d8": JointDesign("joint_nuisance_d8", "nuisance", 8, 24),
    "joint_nuisance_d32": JointDesign("joint_nuisance_d32", "nuisance", 32, 25),
    "joint_missing": JointDesign("joint_missing", "gauss_xcorr", 3, 21, missing=MISSING_FRACTION),
}

_SAS_EPS = np.array([0.5, -0.3, 0.7])
_SAS_DELTA = np.array([1.0, 0.8, 1.2])
_BANANA_C = 0.7


def _truth(design: JointDesign) -> dict[str, np.ndarray]:
    rng = np.random.default_rng([20261125, design.truth_seed])
    d, h = design.d, 8
    out = {
        "proj": rng.normal(0.0, 0.7, size=(N_FEATURES, h)),
        "shift": rng.normal(0.0, 0.5, size=h),
        "mix": rng.normal(0.0, 1.5 / math.sqrt(h), size=(h, d)),
        "scale_dir": rng.normal(0.0, 1.0 / math.sqrt(N_FEATURES), size=(N_FEATURES, d)),
    }
    if design.kind == "heavy_tail":
        g = rng.normal(size=(d, d))
        c = g @ g.T / d + 0.5 * np.eye(d)
        sd = np.sqrt(np.diag(c))
        out["corr"] = c / sd[:, None] / sd[None, :]
    if design.kind == "nuisance":
        loadings = rng.normal(0.0, 0.8, size=(d, 2))
        loadings[:2] *= 1.5  # the targets of interest load strongly on both factors
        out["cov"] = loadings @ loadings.T + 0.3**2 * np.eye(d)
    return out


def true_params(design: JointDesign, x: np.ndarray) -> dict[str, np.ndarray]:
    """Parameters of the true conditional law at ``x [n, p]`` (float64, standard units)."""
    t = _truth(design)
    x = x.astype(np.float64)
    mean = np.tanh(x @ t["proj"] + t["shift"]) @ t["mix"]
    tilt = np.tanh(x @ t["scale_dir"])
    n, d = len(x), design.d
    if design.kind == "gauss_xcorr":
        s = 0.3 * np.exp(0.4 * tilt)
        low = np.repeat(np.eye(d)[None], n, axis=0)
        low[:, 1, 0] = 0.9 * np.tanh(x[:, 0])
        low[:, 2, 0] = 0.5
        low[:, 2, 1] = -0.7 * np.tanh(x[:, 1])
        return {"mean": mean, "tril": low * s[:, None, :]}
    if design.kind == "nongauss":
        return {
            "mean": mean,
            "scale": 0.5 * np.exp(0.3 * tilt),
            "bend": 0.6 + 0.4 * np.tanh(x[:, 0]),
        }
    if design.kind == "heavy_tail":
        s = 0.4 * np.exp(0.4 * tilt)
        chol = np.linalg.cholesky(t["corr"])
        return {"mean": mean, "tril": s[:, :, None] * chol[None]}
    s = 0.5 * np.exp(0.4 * tilt[:, 0])
    chol = np.linalg.cholesky(t["cov"])
    return {"mean": mean, "tril": s[:, None, None] * chol[None]}


def _sas_forward(z: np.ndarray) -> np.ndarray:
    """Standard-scale sinh-arcsinh value ``w`` whose normal-score-like input is ``z``."""
    return np.sinh((np.arcsinh(z) + _SAS_EPS) / _SAS_DELTA)


def _draw_targets(design: JointDesign, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    p = true_params(design, x)
    n, d = len(x), design.d
    eps = rng.normal(size=(n, d))
    if design.kind == "nongauss":
        u1, u2, u3 = eps[:, 0], eps[:, 1], eps[:, 2]
        z = np.stack([u1, u2 + p["bend"] * (u1**2 - 1.0), u3 + _BANANA_C * u1 * u2], axis=1)
        y = p["mean"] + p["scale"] * _sas_forward(z)
    elif design.kind == "heavy_tail":
        g = rng.gamma(STUDENT_DF / 2.0, 2.0 / STUDENT_DF, size=n)
        y = p["mean"] + np.einsum("nij,nj->ni", p["tril"], eps) / np.sqrt(g)[:, None]
    else:
        y = p["mean"] + np.einsum("nij,nj->ni", p["tril"], eps)
    scale, shift = design.units
    return scale * y + shift


def _part(design: JointDesign, n: int, rng: np.random.Generator, shift: float = 0.0) -> dict:
    x = rng.normal(size=(n, N_FEATURES))
    x[:, 0] += shift
    y_full = _draw_targets(design, x, rng)
    mask = rng.random(size=y_full.shape) >= design.missing
    return {
        "x": x.astype(np.float32),
        "y_full": y_full.astype(np.float32),
        "mask": mask,
        "y": np.where(mask, y_full, np.nan).astype(np.float32),
    }


def make_data(design: JointDesign, cfg: HarnessConfig) -> dict[str, dict[str, np.ndarray]]:
    """Train / recal / cal / test parts plus a covariate-shifted test part ``test_shift``.

    Each part holds ``x``, ``y_full`` (complete truth), ``mask`` (``True`` =
    observed) and ``y`` (``NaN`` where missing).  The shifted part is complete.
    """
    sizes = _SIZES_SMOKE if cfg.smoke else _SIZES_FULL
    rng = np.random.default_rng([int(cfg.seed), design.truth_seed, int(100 * design.missing)])
    parts = {
        name: _part(design, n, rng)
        for name, n in zip(("train", "recal", "cal", "test"), sizes, strict=True)
    }
    shifted = _part(design, sizes[3], rng, shift=SHIFT)
    shifted["mask"] = np.ones_like(shifted["mask"])
    shifted["y"] = shifted["y_full"]
    parts["test_shift"] = shifted
    return parts


def load_real(name: str, cfg: HarnessConfig) -> dict[str, dict[str, np.ndarray]]:
    """A real multi-target set: train split carved into train / recal / cal, test capped.

    The outer train/test split is the loader's default unless ``cfg.split_seed`` is set
    (``run_all.py --vary-split`` / ``--split-seed``: repeated random splits).
    """
    from harness.datasets import load_dataset

    split_kw = {} if cfg.split_seed is None else {"seed": int(cfg.split_seed)}
    splits = load_dataset(name, **split_kw)
    X = np.asarray(splits["X_train"], dtype=np.float32)
    Y = np.asarray(splits["y_train"], dtype=np.float32)
    Xte = np.asarray(splits["X_test"], dtype=np.float32)
    Yte = np.asarray(splits["y_test"], dtype=np.float32)
    if Y.ndim == 1:
        raise ValueError(f"{name} has a single target; joint_regression needs d >= 2")
    rng = np.random.default_rng(cfg.seed)
    perm = rng.permutation(len(X))
    if cfg.smoke:
        perm = perm[: min(len(perm), 800)]
    n_rec = n_cal = max(25, len(perm) // 6)
    rec, cal, train = perm[:n_rec], perm[n_rec : n_rec + n_cal], perm[n_rec + n_cal :]
    cap = 300 if cfg.smoke else MAX_REAL_TEST
    if len(Xte) > cap:
        keep = rng.choice(len(Xte), cap, replace=False)
        Xte, Yte = Xte[keep], Yte[keep]

    def part(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
        mask = np.isfinite(y)
        return {"x": x, "y_full": y, "mask": mask, "y": y}

    return {
        "train": part(X[train], Y[train]),
        "recal": part(X[rec], Y[rec]),
        "cal": part(X[cal], Y[cal]),
        "test": part(Xte, Yte),
        "_meta": {
            "source": str(splits.get("_source_url", "")),
            "synthetic_fallback": bool(splits.get("_synthetic_fallback", False)),
        },
    }


# ------------------------------------------------------------------- oracle
class _BananaSASJoint(JointPredictive):
    """True law of ``joint_nongauss``: banana scores through sinh-arcsinh marginals."""

    has_density = True

    def __init__(
        self, params: dict[str, np.ndarray], units: tuple[float, float], dev: torch.device
    ) -> None:
        def f32(a: np.ndarray) -> Tensor:
            return torch.as_tensor(a, dtype=torch.float32, device=dev)

        self.loc = f32(params["mean"])
        self.scale = f32(params["scale"])
        self.bend = f32(params["bend"])
        self.eps = f32(_SAS_EPS)
        self.delta = f32(_SAS_DELTA)
        self.units = units

    @property
    def batch_size(self) -> int:
        return int(self.loc.shape[0])

    @property
    def event_dim(self) -> int:
        return 3

    def _rows(self, like: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        loc, scale, bend = self.loc, self.scale, self.bend
        if like.dim() == 3:
            return loc.unsqueeze(1), scale.unsqueeze(1), bend.unsqueeze(1)
        return loc, scale, bend

    def sample(self, n_samples: int) -> Tensor:
        u = torch.randn(self.batch_size, n_samples, 3, device=self.loc.device)
        loc, scale, bend = self._rows(u)
        u1, u2, u3 = u.unbind(-1)
        z = torch.stack([u1, u2 + bend * (u1**2 - 1.0), u3 + _BANANA_C * u1 * u2], dim=-1)
        w = torch.sinh((torch.asinh(z) + self.eps) / self.delta)
        return self.units[0] * (loc + scale * w) + self.units[1]

    def log_prob(self, y: Tensor, mask: Tensor | None = None) -> Tensor:
        if mask is not None:
            raise NotImplementedError("the banana oracle has no masked density")
        y = self._check(y).to(torch.float64)
        loc, scale, bend = (t.double() for t in self._rows(y))
        eps, delta = self.eps.double(), self.delta.double()
        w = ((y - self.units[1]) / self.units[0] - loc) / scale
        a = delta * torch.asinh(w) - eps
        z = torch.sinh(a)
        log_cosh = a.abs() + torch.log1p(torch.exp(-2.0 * a.abs())) - math.log(2.0)
        log_jac = delta.log() + log_cosh - 0.5 * torch.log1p(w.square()) - scale.log()
        z1, z2, z3 = z.unbind(-1)
        u2 = z2 - bend * (z1.square() - 1.0)
        u3 = z3 - _BANANA_C * z1 * u2
        log_q = -0.5 * (z1.square() + u2.square() + u3.square()) - 1.5 * math.log(2.0 * math.pi)
        out = log_q + log_jac.sum(-1) - 3.0 * math.log(self.units[0])
        return out.to(torch.float32)


class _StudentTJoint(JointPredictive):
    """Multivariate Student-t law ``mean + L t``, ``t ~ t_nu(0, I)`` (``joint_heavy_tail``)."""

    has_density = True

    def __init__(self, mean: Tensor, scale_tril: Tensor, df: float) -> None:
        self.loc = mean
        self.scale_tril = scale_tril
        self.df = float(df)

    @property
    def batch_size(self) -> int:
        return int(self.loc.shape[0])

    @property
    def event_dim(self) -> int:
        return int(self.loc.shape[1])

    def sample(self, n_samples: int) -> Tensor:
        n, d = self.loc.shape
        eps = torch.randn(n, n_samples, d, device=self.loc.device)
        half = torch.tensor(self.df / 2.0, device=self.loc.device)
        g = torch.distributions.Gamma(half, half).sample((n, n_samples, 1))
        return self.loc.unsqueeze(1) + (eps / g.sqrt()) @ self.scale_tril.mT

    def log_prob(self, y: Tensor, mask: Tensor | None = None) -> Tensor:
        if mask is not None:
            raise NotImplementedError("the Student-t oracle has no masked density")
        y = self._check(y).to(torch.float64)
        y3 = y if y.dim() == 3 else y.unsqueeze(1)
        tril = self.scale_tril.double()
        resid = y3 - self.loc.double().unsqueeze(1)
        w = torch.linalg.solve_triangular(tril, resid.mT, upper=False).mT
        q = w.square().sum(-1)
        nu, d = self.df, self.event_dim
        const = math.lgamma((nu + d) / 2) - math.lgamma(nu / 2) - 0.5 * d * math.log(nu * math.pi)
        half_log_det = tril.diagonal(dim1=-2, dim2=-1).log().sum(-1, keepdim=True)
        out = const - half_log_det - 0.5 * (nu + d) * torch.log1p(q / nu)
        return (out if y.dim() == 3 else out[:, 0]).to(torch.float32)

    def mean(self, n_samples: int = 512) -> Tensor:
        return self.loc

    def covariance(self, n_samples: int = 512) -> Tensor:
        return self.df / (self.df - 2.0) * self.scale_tril @ self.scale_tril.mT


def oracle_predictive(
    design: JointDesign, x: np.ndarray, dev: torch.device | None = None
) -> JointPredictive:
    """The true conditional law at ``x`` (in the design's reporting units)."""
    dev = dev or torch.device("cpu")
    p = true_params(design, x)
    if design.kind == "nongauss":
        return _BananaSASJoint(p, design.units, dev)
    mean = torch.as_tensor(p["mean"], dtype=torch.float32, device=dev)
    tril = torch.as_tensor(p["tril"], dtype=torch.float32, device=dev)
    if design.kind == "heavy_tail":
        return _StudentTJoint(mean, tril, STUDENT_DF)
    return GaussianJoint(mean, tril)


# ---------------------------------------------------------------- utilities
def _t(a: np.ndarray, dev: torch.device) -> Tensor:
    return torch.as_tensor(np.asarray(a), dtype=torch.float32).to(dev)


def _complete(part: dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray(part["mask"]).all(axis=1)


def _version(pkg: str) -> str:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return ""


def _device() -> torch.device:
    dev = current_device()
    return torch.device("cpu") if dev.type == "mps" else dev


@dataclass
class _Fitted:
    """A fitted row: ``make(x)`` builds the predictive of the rows of ``x``."""

    make: Callable[[np.ndarray], JointPredictive]
    gaussian: bool = False  # closed-form Gaussian moments (NEES, conditioning)
    info: dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    model: JointRegressor | None = None


@dataclass
class _Ctx:
    dataset: str
    design: JointDesign | None
    data: dict[str, Any]
    cfg: HarnessConfig
    budget: Budget
    dev: torch.device
    oracle_lp: Tensor | None = None
    cache: dict[str, Any] = field(default_factory=dict)

    @property
    def d(self) -> int:
        return int(self.data["train"]["y"].shape[1])

    @property
    def missing(self) -> bool:
        return not bool(np.asarray(self.data["cal"]["mask"]).all()) or not bool(
            np.asarray(self.data["test"]["mask"]).all()
        )

    @property
    def n_draws(self) -> int:
        return min(self.budget.n_draws, 100) if self.d > 16 else self.budget.n_draws


def _standardiser(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ...]:
    xm, xs = x.mean(0), x.std(0) + 1e-6
    ym, ys = np.nanmean(y, 0), np.nanstd(y, 0) + 1e-6
    return xm, xs, ym, ys


# ------------------------------------------------------------- estimator rows
def _regressor_kwargs(ctx: _Ctx) -> dict[str, Any]:
    b = ctx.budget
    return {
        "hidden": b.hidden,
        "max_epochs": b.max_epochs,
        "patience": b.patience,
        "batch_size": b.batch_size,
        "lr": b.lr,
        "weight_decay": b.weight_decay,
        "device": ctx.dev,
        "seed": int(ctx.cfg.seed),
    }


def _fit_regressor(ctx: _Ctx, method: str) -> _Fitted:
    train = ctx.data["train"]
    if method == "cv5":
        model = JointRegressor("auto", cv=5, **_regressor_kwargs(ctx)).fit(train["x"], train["y"])
        probe = model.region(train["x"][:2])
        if not isinstance(probe, CrossConformalRegion):
            raise TypeError(f"JointRegressor(cv=5).region gave {type(probe).__name__}")
    elif method.startswith(LOCATION_PREFIX):
        head = cast(Any, method.removeprefix(LOCATION_PREFIX))
        model = JointRegressor(head, location="mse", **_regressor_kwargs(ctx)).fit(
            train["x"], train["y"]
        )
    else:
        model = JointRegressor(method, **_regressor_kwargs(ctx)).fit(train["x"], train["y"])
    weights = [] if model.weights_ is None else [round(float(w), 4) for w in model.weights_]
    info: dict[str, Any] = {
        "Members": list(model.members_),
        "StackingWeights": dict(zip(model.members_, weights, strict=True)),
        "ValLogScore": {k: round(v, 4) for k, v in model.validation_log_score_.items()},
        "ValEnergyScore": {k: round(v, 4) for k, v in model.validation_energy_score_.items()},
        "MarginalEngine": model.marginal_engine_,
        "MarginalScores": {k: round(v, 4) for k, v in model.marginal_scores_.items()},
        "DependenceScores": {k: round(v, 4) for k, v in model.dependence_scores_.items()},
        "ChosenRung": model.dependence_,
        "RecalScale": None if model.scale_ is None else [round(float(s), 4) for s in model.scale_],
        "BatchSize": int(model.batch_size_),
        "Location": model.location,
    }
    what = "JointRegressor(cv=5)" if method == "cv5" else f"JointRegressor(method={method!r})"
    if method.startswith(LOCATION_PREFIX):
        what = f"JointRegressor(method={method.removeprefix(LOCATION_PREFIX)!r}, location='mse')"
    if method == "cv5":
        info["Folds"] = 5
        info["FoldChoices"] = model.fold_choices_
        what += (
            f": 5 fold models, out-of-fold stacking and recalibration, cross-conformal region "
            f"(proven coverage at least 1 - 2 alpha; {model.n_train_} training rows per fold "
            f"model, {model.n_conformal_} calibration rows)"
        )
    notes = (
        f"{what}; members={info['Members']}, "
        f"weights={info['StackingWeights']}, marginals={info['MarginalEngine']}, "
        f"rung={info['ChosenRung']}, "
        f"dependence={info['DependenceScores']}, recal_scale={info['RecalScale']}"
    )
    return _Fitted(
        model.predict,
        gaussian=(method in ("gaussian", f"{LOCATION_PREFIX}gaussian")),
        info=info,
        notes=notes,
        model=model,
    )


# ---------------------------------------------------------------- the ladder
_RUNGS = (
    "Independence",
    "AffineIndependence",
    "SchaakeShuffle",
    "GaussianCopula",
    "AffineGaussianCopula",
    "ConditionalGaussianCopula",
    "MixtureDependence",
    "FlowDependence",
    "VineCopula",
)
#: Rungs that are harness comparators, not library rungs: fitted on the same scores but
#: left out of ``select_dependence``, so ``ChosenRung`` stays the library ladder's choice.
_EXTERNAL_RUNGS = ("VineCopula",)


def _ladder(ctx: _Ctx) -> dict[str, Any]:
    """Quantile-network marginals, out-of-fold normal scores and every rung (cached)."""
    if "ladder" in ctx.cache:
        return ctx.cache["ladder"]  # type: ignore[no-any-return]
    b, dev = ctx.budget, ctx.dev
    train = ctx.data["train"]
    keep = _complete(train)
    x, y = train["x"][keep], train["y"][keep]
    xm, xsd, ym, ysd = _standardiser(x, y)
    xs, ys = _t((x - xm) / xsd, dev), _t((y - ym) / ysd, dev)
    gen = torch.Generator().manual_seed(int(ctx.cfg.seed))
    perm = torch.randperm(len(x), generator=gen)
    n_val = max(8, int(round(LADDER_VAL_FRACTION * len(x))))
    val, rows = perm[:n_val].to(dev), perm[n_val:].to(dev)

    t0 = perf_counter()
    template = QuantileNetworkEngine(
        hidden=b.hidden,
        max_epochs=b.max_epochs,
        patience=b.patience,
        batch_size=b.batch_size,
        lr=b.lr,
        weight_decay=b.weight_decay,
        seed=int(ctx.cfg.seed),
    )
    folds = torch.randperm(int(rows.numel()), generator=gen).to(dev)
    z_parts, row_parts = [], []
    for fold in range(N_FOLDS):
        held = rows[folds[fold::N_FOLDS]]
        rest_mask = torch.ones(rows.numel(), dtype=torch.bool, device=dev)
        rest_mask[folds[fold::N_FOLDS]] = False
        rest = rows[rest_mask]
        engine = copy.deepcopy(template).fit(xs[rest], ys[rest])
        z_parts.append(engine.predict(xs[held]).normal_scores(ys[held]))
        row_parts.append(held)
    z_train, z_rows = torch.cat(z_parts), torch.cat(row_parts)
    engine = copy.deepcopy(template).fit(xs[rows], ys[rows])
    z_val = engine.predict(xs[val]).normal_scores(ys[val])
    engine_s = perf_counter() - t0

    epochs: dict[str, Any] = {} if b.rung_epochs is None else {"max_epochs": b.rung_epochs}
    seed = int(ctx.cfg.seed)
    rungs = {
        "Independence": IndependenceDependence(),
        "AffineIndependence": IndependenceDependence(affine=True),
        "SchaakeShuffle": SchaakeShuffle(),
        "GaussianCopula": GaussianCopula(),
        "AffineGaussianCopula": GaussianCopula(affine=True),
        "ConditionalGaussianCopula": ConditionalGaussianCopula(seed=seed, **epochs),
        "MixtureDependence": MixtureDependence(seed=seed, **epochs),
        "FlowDependence": FlowDependence(seed=seed, **epochs),
    }
    for rung in rungs.values():
        rung.fit(z_train, xs[z_rows])
    chosen, table = select_dependence(list(rungs.values()), z_val, xs[val])
    # Harness comparators on the same scores; a failure (package absent) fails their row only.
    external_errors: dict[str, BaseException] = {}
    try:
        vine = VineDependence(seed=seed).fit(z_train)
        rungs["VineCopula"] = vine
    except Exception as exc:  # noqa: BLE001 -- reported on the ladder_VineCopula row
        external_errors["VineCopula"] = exc
    out = {
        "engine": engine,
        "rungs": rungs,
        "external_errors": external_errors,
        "chosen": next(k for k, v in rungs.items() if v is chosen),
        "table": {k: round(v, 4) for k, v in table.items()},
        "stats": (xm, xsd, ym, ysd),
        "engine_s": engine_s,
        "z_val": z_val,
        "x_val": xs[val],
    }
    ctx.cache["ladder"] = out
    return out


def _sklar_make(
    ctx: _Ctx, lad: dict[str, Any], rung: str, adapt: Callable[[QuantileMarginals], Any] | None
) -> Callable[[np.ndarray], JointPredictive]:
    xm, xsd, ym, ysd = lad["stats"]
    loc, scale = _t(ym, ctx.dev), _t(ysd, ctx.dev)

    def make(x: np.ndarray) -> JointPredictive:
        xs = _t((x - xm) / xsd, ctx.dev)
        with torch.no_grad():
            marg = lad["engine"].predict(xs)
            if adapt is not None:
                marg = adapt(marg)
            scores = lad["rungs"][rung].predictive(int(xs.shape[0]), xs)
        return AffineJoint(SklarJoint(marg, scores), loc, scale)

    return make


def _ladder_row(ctx: _Ctx, rung: str) -> _Fitted:
    lad = _ladder(ctx)
    if rung in lad["external_errors"]:
        raise lad["external_errors"][rung]
    dep = lad["rungs"][rung]
    info: dict[str, Any] = {
        "ChosenRung": lad["chosen"],
        "DependenceScores": lad["table"],
        "EngineTrain_s": lad["engine_s"],
        "RungFit_s": float(dep.fit_time_),
    }
    if dep.has_density:
        drift = dep.marginal_drift(lad["z_val"], lad["x_val"] if dep.conditional else None)
        info["ScoreDriftMaxAbsMean"] = float(drift["mean"].abs().max())
        info["ScoreDriftMaxAbsStdM1"] = float((drift["std"] - 1.0).abs().max())
    notes = (
        f"QuantileNetworkEngine marginals (out-of-fold scores, {N_FOLDS} folds) + {rung}; "
        f"select_dependence chose {lad['chosen']} (table {lad['table']})"
    )
    info["_train_s"] = lad["engine_s"] + float(dep.fit_time_)
    return _Fitted(_sklar_make(ctx, lad, rung, None), info=info, notes=notes)


def _as_quantile(marg: Any) -> QuantileMarginals:
    if not isinstance(marg, QuantileMarginals):
        raise TypeError(f"QuantileNetworkEngine returned {type(marg).__name__}")
    return marg


def _gaussian_adapter(marg: Any) -> GaussianMarginals:
    q = _as_quantile(marg)
    n, d = q.batch_size, q.event_dim

    def at(p: float) -> Tensor:
        return q.icdf(torch.full((n, d), p, dtype=q.knots.dtype, device=q.knots.device))

    lo, hi = at(float(stats.norm.cdf(-1.0))), at(float(stats.norm.cdf(1.0)))
    return GaussianMarginals(at(0.5), (0.5 * (hi - lo)).clamp_min(1e-4))


def _binned_adapter(marg: Any) -> BinnedMarginals:
    q = _as_quantile(marg)
    levels = q.levels.reshape(-1)
    probs = levels.diff().expand(q.batch_size, q.event_dim, -1).contiguous()
    tail = float(levels[0] + (1.0 - levels[-1]))
    return BinnedMarginals(q.knots, probs, tail_mass=tail)


def _sample_adapter(n_draws: int, seed: int) -> Callable[[Any], SampleMarginals]:
    def adapt(marg: Any) -> SampleMarginals:
        q = _as_quantile(marg)
        gen = torch.Generator().manual_seed(seed)
        u = torch.rand(q.batch_size, n_draws, q.event_dim, generator=gen)
        u = u.clamp(1e-6, 1 - 1e-6).to(q.knots.device, q.knots.dtype)
        return SampleMarginals(q.icdf(u))

    return adapt


def _adapter_row(ctx: _Ctx, method: str) -> _Fitted:
    lad = _ladder(ctx)
    kind = method.removeprefix("adapter_")
    adapt: Callable[[Any], Any]
    if kind == "GaussianMarginals":
        adapt = _gaussian_adapter
    elif kind == "BinnedMarginals":
        adapt = _binned_adapter
    else:
        adapt = _sample_adapter(200, int(ctx.cfg.seed))
    notes = (
        f"the ladder's QuantileNetworkEngine marginals re-expressed as {kind}, joined by the "
        "ladder's GaussianCopula (ladder_GaussianCopula is the QuantileMarginals reference)"
    )
    info = {"_train_s": lad["engine_s"] + float(lad["rungs"]["GaussianCopula"].fit_time_)}
    return _Fitted(_sklar_make(ctx, lad, "GaussianCopula", adapt), info=info, notes=notes)


def _mixture_marginals_row(ctx: _Ctx) -> _Fitted:
    """``MixtureNetworkEngine`` marginals on the ladder's rows, joined by its GaussianCopula."""
    lad = _ladder(ctx)
    b, dev = ctx.budget, ctx.dev
    train = ctx.data["train"]
    keep = _complete(train)
    xm, xsd, ym, ysd = lad["stats"]
    xs = _t((train["x"][keep] - xm) / xsd, dev)
    ys = _t((train["y"][keep] - ym) / ysd, dev)
    t0 = perf_counter()
    engine = MixtureNetworkEngine(
        hidden=b.hidden,
        max_epochs=b.max_epochs,
        patience=b.patience,
        batch_size=b.batch_size,
        lr=b.lr,
        weight_decay=b.weight_decay,
        seed=int(ctx.cfg.seed),
    ).fit(xs, ys)
    engine_s = perf_counter() - t0
    loc, scale = _t(ym, dev), _t(ysd, dev)
    copula = lad["rungs"]["GaussianCopula"]

    def make(x: np.ndarray) -> JointPredictive:
        xn = _t((x - xm) / xsd, dev)
        with torch.no_grad():
            marg = engine.predict(xn)
            if not isinstance(marg, MixtureMarginals):
                raise TypeError(f"MixtureNetworkEngine returned {type(marg).__name__}")
            scores = copula.predictive(int(xn.shape[0]), xn)
        return AffineJoint(SklarJoint(marg, scores), loc, scale)

    notes = (
        "MixtureNetworkEngine marginals (per-target Gaussian mixtures trained by likelihood, "
        "same rows and budget as the ladder's quantile engine), joined by the ladder's "
        "GaussianCopula (fitted on the quantile engine's out-of-fold scores); "
        "ladder_GaussianCopula is the QuantileMarginals reference"
    )
    info = {"_train_s": engine_s + float(copula.fit_time_)}
    return _Fitted(make, info=info, notes=notes)


# ------------------------------------------------------------ recalibration
def _recal_base(ctx: _Ctx) -> Callable[[np.ndarray], GaussianJoint]:
    if "recal_base" not in ctx.cache:
        train = ctx.data["train"]
        t0 = perf_counter()
        model = JointRegressor("gaussian", recalibrate=False, **_regressor_kwargs(ctx)).fit(
            train["x"], train["y"]
        )

        def make(x: np.ndarray) -> GaussianJoint:
            with torch.no_grad():
                p = model.predict(x)
                return GaussianJoint.from_covariance(p.mean(), SHRINK * p.covariance())

        ctx.cache["recal_base"] = (make, perf_counter() - t0)
    return ctx.cache["recal_base"][0]  # type: ignore[no-any-return]


def _recal_row(ctx: _Ctx, method: str) -> _Fitted:
    base = _recal_base(ctx)
    base_s = float(ctx.cache["recal_base"][1])
    rec = ctx.data["recal"]
    kind = method.removeprefix("recal_")
    y = _t(np.nan_to_num(rec["y"]), ctx.dev)
    mask = torch.as_tensor(rec["mask"]).to(ctx.dev)
    masked = not bool(mask.all())
    t0 = perf_counter()
    note = f"Gaussian head with covariance x {SHRINK} (over-confident)"
    if kind == "None":
        make: Callable[[np.ndarray], JointPredictive] = base
    elif kind == "Scale":
        scale_rec = ScaleRecalibrator(objective="nll").fit(
            base(rec["x"]), y, mask if masked else None
        )
        note += f"; ScaleRecalibrator(nll) factors {scale_rec.scale_.tolist()}"  # type: ignore[union-attr]

        def make(x: np.ndarray) -> JointPredictive:
            return scale_rec.transform(base(x))
    elif kind == "Latent":
        keep = _complete(rec)
        latent_rec = LatentRecalibrator().fit(base(rec["x"][keep]), y[torch.as_tensor(keep)])
        note += "; LatentRecalibrator (complete recalibration rows)"

        def make(x: np.ndarray) -> JointPredictive:
            return latent_rec.transform(base(x))
    elif kind == "Marginal":
        marg_rec = MarginalRecalibrator().fit(base(rec["x"]), y, mask if masked else None)
        note += "; MarginalRecalibrator (per-target conformal calibrators)"

        def make(x: np.ndarray) -> JointPredictive:
            return marg_rec.transform(base(x))
    else:
        raise ValueError(method)
    info = {"_train_s": base_s + perf_counter() - t0}
    return _Fitted(make, gaussian=(kind == "None"), info=info, notes=note)


# ---------------------------------------------------------------- baselines
def _unconditional(ctx: _Ctx) -> _Fitted:
    train = ctx.data["train"]
    y = train["y"][_complete(train)].astype(np.float64)
    mean, cov = y.mean(0), np.cov(y, rowvar=False)
    chol = _t(np.linalg.cholesky(cov), ctx.dev)
    loc = _t(mean, ctx.dev)

    def make(x: np.ndarray) -> JointPredictive:
        return GaussianJoint(loc.expand(len(x), -1), chol)

    return _Fitted(make, gaussian=True, notes="N(mean, cov) of the complete training targets")


class _MVNHead(nn.Module):
    def __init__(self, p: int, d: int, hidden: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = p
        for h in hidden:
            layers += [nn.Linear(width, h), nn.SiLU()]
            width = h
        layers.append(nn.Linear(width, d + d * (d + 1) // 2))
        self.net = nn.Sequential(*layers)
        self.d = d
        rows, cols = torch.tril_indices(d, d, offset=-1)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("cols", cols, persistent=False)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        out = self.net(x)
        d = self.d
        diag = nn.functional.softplus(out[:, d : 2 * d] + 0.5413) + 1e-4
        tril = torch.diag_embed(diag)
        tril[:, self.rows, self.cols] = out[:, 2 * d :]
        return out[:, :d], tril


def _fit_adam(
    module: nn.Module,
    nll: Callable[[Tensor], Tensor],
    train: Tensor,
    val: Tensor,
    b: Budget,
    gen: torch.Generator,
) -> int:
    """AdamW with early stopping (the estimator's budget); restores the best weights."""
    dev = train.device
    opt = torch.optim.AdamW(module.parameters(), lr=b.lr, weight_decay=b.weight_decay)
    best, best_state, wait, epochs = math.inf, copy.deepcopy(module.state_dict()), 0, 0
    for epoch in range(b.max_epochs):
        module.train()
        order = train[torch.randperm(len(train), generator=gen).to(dev)]
        for start in range(0, len(order), b.batch_size):
            loss = nll(order[start : start + b.batch_size])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(module.parameters(), 10.0)
            opt.step()
        module.eval()
        with torch.no_grad():
            current = float(nll(val))
        epochs = epoch + 1
        if current < best - 1e-6:
            best, best_state, wait = current, copy.deepcopy(module.state_dict()), 0
        else:
            wait += 1
            if wait >= b.patience:
                break
    module.load_state_dict(best_state)
    module.eval()
    return epochs


def _density_ensemble(ctx: _Ctx) -> _Fitted:
    """``DensityEnsemble`` of independently trained conditional spline flows."""
    b, dev = ctx.budget, ctx.dev
    train, rec = ctx.data["train"], ctx.data["recal"]
    keep = _complete(train)
    x, y = train["x"][keep], train["y"][keep]
    xm, xsd, ym, ysd = _standardiser(x, y)
    xs, ys = _t((x - xm) / xsd, dev), _t((y - ym) / ysd, dev)
    d, width = y.shape[1], b.hidden[-1]
    bound = recommended_tail_bound(ys.cpu())
    heads: list[nn.Module] = []
    encoders: list[nn.Module] = []
    epochs = []
    for member in range(N_ENSEMBLE):
        seed = int(ctx.cfg.seed) + 1000 * (member + 1)
        torch.manual_seed(seed)
        layers: list[nn.Module] = []
        w_in = xs.shape[1]
        for h in b.hidden[:-1]:
            layers += [nn.Linear(w_in, h), nn.SiLU()]
            w_in = h
        encoder = nn.Sequential(*layers, nn.Linear(w_in, width)).to(dev)
        flow = create_flow_model(
            n_features=d,
            context_dim=width,
            flow_type="nsf",
            n_transforms=3,
            hidden_features=[64, 64],
            bound=bound,
        )
        head = NormalizingFlowLoss(flow=flow).to(dev)
        both = nn.ModuleList([encoder, head])
        gen = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(x), generator=gen)
        n_val = max(8, int(round(0.15 * len(x))))
        val, tr = perm[:n_val].to(dev), perm[n_val:].to(dev)

        def nll(idx: Tensor, encoder: nn.Module = encoder, head: nn.Module = head) -> Tensor:
            return -head.log_prob(encoder(xs[idx]), ys[idx]).mean()

        epochs.append(_fit_adam(both, nll, tr, val, b, gen))
        heads.append(head)
        encoders.append(encoder)
    ensemble = DensityEnsemble(heads, encoders).eval()
    rec_keep = _complete(rec)
    with torch.no_grad():
        ensemble.fit_weights(
            _t((rec["x"][rec_keep] - xm) / xsd, dev), _t((rec["y"][rec_keep] - ym) / ysd, dev)
        )
    weights = [round(float(w), 4) for w in ensemble.mixture_weights]
    loc_y, scale_y = _t(ym, dev), _t(ysd, dev)

    def make(x_new: np.ndarray) -> JointPredictive:
        context = _t((x_new - xm) / xsd, dev)
        return AffineJoint(ConditionalModelJoint(ensemble, context, d), loc_y, scale_y)

    notes = (
        f"DensityEnsemble of {N_ENSEMBLE} conditional NSF flows (MLP encoder, 3 transforms, "
        "same budget as the flow rows, independent seeds), weights fitted on the recalibration "
        f"split ({weights}), wrapped by ConditionalModelJoint"
    )
    return _Fitted(make, info={"Epochs": epochs, "EnsembleWeights": weights}, notes=notes)


def _torch_mvn(ctx: _Ctx) -> _Fitted:
    b, dev = ctx.budget, ctx.dev
    train = ctx.data["train"]
    keep = _complete(train)
    x, y = train["x"][keep], train["y"][keep]
    xm, xsd, ym, ysd = _standardiser(x, y)
    xs, ys = _t((x - xm) / xsd, dev), _t((y - ym) / ysd, dev)
    torch.manual_seed(int(ctx.cfg.seed))
    head = _MVNHead(x.shape[1], y.shape[1], b.hidden).to(dev)
    gen = torch.Generator().manual_seed(int(ctx.cfg.seed))
    perm = torch.randperm(len(x), generator=gen)
    n_val = max(8, int(round(0.15 * len(x))))
    val, tr = perm[:n_val].to(dev), perm[n_val:].to(dev)

    def nll(idx: Tensor) -> Tensor:
        loc, tril = head(xs[idx])
        return (
            -torch.distributions.MultivariateNormal(loc, scale_tril=tril).log_prob(ys[idx]).mean()
        )

    epochs = _fit_adam(head, nll, tr, val, b, gen)
    loc_y, scale_y = _t(ym, dev), _t(ysd, dev)

    def make(x_new: np.ndarray) -> JointPredictive:
        with torch.no_grad():
            loc, tril = head(_t((x_new - xm) / xsd, dev))
        mvn = torch.distributions.MultivariateNormal(loc, scale_tril=tril)
        base = as_joint(mvn)  # dispatches a torch Distribution to DistributionJoint
        if not isinstance(base, DistributionJoint):
            raise TypeError(f"as_joint(MultivariateNormal) gave {type(base).__name__}")
        return AffineJoint(base, loc_y, scale_y)

    notes = (
        "hand-written baseline: MLP -> (mean, Cholesky), torch.distributions.MultivariateNormal "
        "NLL on standardised targets, AdamW + early stopping (same budget), complete rows; "
        "wrapped by as_joint (DistributionJoint)"
    )
    return _Fitted(make, gaussian=True, info={"Epochs": epochs}, notes=notes)


COPULA_WIDTH = 128
COPULA_BINS = 8


def _copula_spline(ctx: _Ctx) -> _Fitted:
    """``GaussianCopulaSplineHead`` on an MLP encoder, exact masked NLL, through ``as_joint``."""
    b, dev = ctx.budget, ctx.dev
    train = ctx.data["train"]
    x, y, obs = train["x"], train["y"], np.asarray(train["mask"])
    xm, xsd, ym, ysd = _standardiser(x, y)
    xs = _t((x - xm) / xsd, dev)
    ys = _t(np.where(obs, (y - ym) / ysd, 0.0), dev)
    mask = torch.as_tensor(obs).to(dev)
    torch.manual_seed(int(ctx.cfg.seed))
    width = b.hidden[-1]
    layers: list[nn.Module] = []
    w_in = xs.shape[1]
    for h in b.hidden[:-1]:
        layers += [nn.Linear(w_in, h), nn.SiLU()]
        w_in = h
    encoder = nn.Sequential(*layers, nn.Linear(w_in, width))
    head = GaussianCopulaSplineHead(width, y.shape[1], width=COPULA_WIDTH, bins=COPULA_BINS)
    model = nn.ModuleList([encoder, head]).to(dev)
    gen = torch.Generator().manual_seed(int(ctx.cfg.seed))
    perm = torch.randperm(len(x), generator=gen)
    n_val = max(8, int(round(0.15 * len(x))))
    val, tr = perm[:n_val].to(dev), perm[n_val:].to(dev)

    def nll(idx: Tensor) -> Tensor:
        # Exact NLL of the observed sub-vector (missing targets integrated out by the head).
        return -head.intrinsic_log_prob(encoder(xs[idx]), ys[idx], mask[idx]).mean()

    epochs = _fit_adam(model, nll, tr, val, b, gen)
    loc_y, scale_y = _t(ym, dev), _t(ysd, dev)

    def make(x_new: np.ndarray) -> JointPredictive:
        with torch.no_grad():
            context = encoder(_t((x_new - xm) / xsd, dev))
        base = as_joint(head, context)
        if not isinstance(base, CopulaSplineJoint):
            raise TypeError(f"as_joint(GaussianCopulaSplineHead) gave {type(base).__name__}")
        return AffineJoint(base, loc_y, scale_y)

    notes = (
        f"GaussianCopulaSplineHead (width {COPULA_WIDTH}, {COPULA_BINS} bins) on an MLP encoder, "
        "exact masked NLL on every training row (missing targets integrated out), same budget; "
        "predictive through as_joint (CopulaSplineJoint)"
    )
    return _Fitted(make, info={"Epochs": epochs}, notes=notes)


def sls_region_row(ctx: _Ctx) -> dict[str, Any]:
    """SLS regions: ``SLSLoss`` (multivariate_intervals recipe) + ``SLSConformal`` -> ``SLSRegion``."""
    b, dev = ctx.budget, ctx.dev
    train, cal, test = ctx.data["train"], ctx.data["cal"], ctx.data["test"]
    keep = _complete(train)
    x, y = train["x"][keep], train["y"][keep]
    xm, xsd, ym, ysd = _standardiser(x, y)
    d = y.shape[1]
    hidden = b.hidden[-1]
    t0 = perf_counter()
    torch.manual_seed(int(ctx.cfg.seed))
    model = _MultiOutputMLP(x.shape[1], hidden, out_dim=hidden).to(dev)
    loss_fn = SLSLoss(
        d=d,
        context_dim=hidden,
        K=1,
        mode="full",
        hidden_dim=64,
        n_transforms=4,
        tau=1.0 - ALPHA,
        warmup_steps=50,
    ).to(dev)
    sls_cfg = HarnessConfig(
        seed=int(ctx.cfg.seed),
        epochs=b.max_epochs,
        batch_size=b.batch_size,
        lr=b.lr,
        smoke=ctx.cfg.smoke,
    )
    info = _train_sls_early_stop(
        model, loss_fn, _t((x - xm) / xsd, dev), _t((y - ym) / ysd, dev), sls_cfg
    )
    cal_keep = _complete(cal)
    with torch.no_grad():
        ctx_cal = model(_t((cal["x"][cal_keep] - xm) / xsd, dev))
        conformal = SLSConformal(loss_fn, alpha=ALPHA)
        conformal.calibrate(ctx_cal, _t((cal["y_full"][cal_keep] - ym) / ysd, dev))
        train_s = perf_counter() - t0
        t1 = perf_counter()
        region = as_joint(conformal, model(_t((test["x"] - xm) / xsd, dev)))
        if not isinstance(region, SLSRegion):
            raise TypeError(f"as_joint(SLSConformal) gave {type(region).__name__}")
        y_std = _t((test["y_full"] - ym) / ysd, dev)
        covered = region.contains(y_std).cpu()
    # Volumes in data units: the standardisation adds sum_j log sd_j.
    lv, lv_se, inf_frac = _volume(region, ctx.budget.volume_samples)
    shift = float(np.log(ysd).sum())
    x_test = torch.as_tensor(test["x"], dtype=torch.float64)
    slab = worst_slab_coverage(
        x_test, covered, n_directions=b.slab_directions, seed=int(ctx.cfg.seed)
    )
    gap = conditional_coverage_gap(x_test, covered, ALPHA, seed=int(ctx.cfg.seed))
    out: dict[str, Any] = {
        "RegionType": type(region).__name__,
        "DefaultScore": "SLS",
        "Coverage90_SLS": float(covered.double().mean()),
        "LogVolume90_SLS": None if lv is None else lv + shift,
        "LogVolume90SE_SLS": lv_se,
        "WorstSlabCoverage90": float(slab.coverage),
        "WorstSlabCoverage90SE": float(slab.standard_error),
        "CondCoverageGap": float(gap.brier),
        "CondCoverageGapSE": float(gap.brier_se),
        "CondCoverageGapP": float(gap.p_value),
        "NCal": int(cal_keep.sum()),
        "NCalComplete": int(cal_keep.sum()),
        "SLSBestEpoch": info["best_epoch"],
        "SLSEpochs": info["epochs_run"],
        "SLSValRegionCoverage": info["val_region_coverage"],
        "train_s": train_s,
        "eval_s": perf_counter() - t1,
    }
    if inf_frac > 0:
        out["LogVolume90InfFrac_SLS"] = inf_frac
    out["_notes"] = (
        "SLSLoss (K=1, full frontier, 4 flow transforms, tau=0.9, warmup 50; "
        "multivariate_intervals recipe, early stopping on held-out region coverage) on "
        "standardised complete training rows, SLSConformal on the complete calibration rows, "
        "region through as_joint (SLSRegion); log-volume in data units"
    )
    return out


def _ngboost(ctx: _Ctx) -> _Fitted:
    from ngboost import NGBRegressor
    from ngboost.distns import MultivariateNormal

    train = ctx.data["train"]
    keep = _complete(train)
    x, y = train["x"][keep], train["y"][keep]
    xm, xsd, ym, ysd = _standardiser(x, y)
    d = y.shape[1]
    ngb = NGBRegressor(
        Dist=MultivariateNormal(d),
        n_estimators=ctx.budget.ngboost_trees,
        verbose=False,
        random_state=int(ctx.cfg.seed),
    )
    ngb.fit((x - xm) / xsd, (y - ym) / ysd)
    loc_y, scale_y = _t(ym, ctx.dev), _t(ysd, ctx.dev)

    def make(x_new: np.ndarray) -> JointPredictive:
        dist = ngb.pred_dist((x_new - xm) / xsd)
        cov = _t(np.asarray(dist.cov), ctx.dev)
        base = GaussianJoint.from_covariance(_t(np.asarray(dist.loc), ctx.dev), cov)
        return AffineJoint(base, loc_y, scale_y)

    notes = f"NGBRegressor(Dist=MultivariateNormal({d}), n_estimators={ctx.budget.ngboost_trees})"
    return _Fitted(make, gaussian=True, notes=notes)


def _engression(ctx: _Ctx) -> _Fitted:
    from engression import engression

    train = ctx.data["train"]
    keep = _complete(train)
    x, y = train["x"][keep], train["y"][keep]
    xm, xsd, _, _ = _standardiser(x, y)
    b = ctx.budget
    model = engression(
        torch.as_tensor((x - xm) / xsd, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32),
        num_layer=3,
        hidden_dim=b.hidden[0],
        noise_dim=100,
        lr=b.lr,
        num_epochs=b.engression_epochs,
        batch_size=b.batch_size,
        standardize=True,
        device=str(ctx.dev),
        verbose=False,
    )
    d, n_draws = y.shape[1], ctx.n_draws

    def make(x_new: np.ndarray) -> JointPredictive:
        xt = torch.as_tensor((x_new - xm) / xsd, dtype=torch.float32)
        draws = torch.as_tensor(model.sample(xt, sample_size=n_draws, expand_dim=True))
        if draws.dim() == 2:
            draws = draws.unsqueeze(1)
        if draws.shape[1] == d and draws.shape[2] == n_draws:
            draws = draws.transpose(1, 2)  # engression returns [n, d, S]
        return SampleJoint(draws.to(ctx.dev, torch.float32))

    notes = f"engression (energy-score generative model), {b.engression_epochs} epochs, draws only"
    return _Fitted(make, notes=notes)


# --------------------------------------------------------------- evaluation
def _nll_block(lp: Tensor, ref: Tensor | None, prefix: str = "") -> dict[str, Any]:
    lp = lp.double().cpu()
    finite = torch.isfinite(lp)
    n_ok = int(finite.sum())
    out: dict[str, Any] = {
        f"NLL{prefix}": float(-lp[finite].mean()) if n_ok else None,
        f"NLLSE{prefix}": float(lp[finite].std() / math.sqrt(n_ok)) if n_ok > 1 else None,
        f"NLLNonFiniteFrac{prefix}": float(1.0 - finite.double().mean()),
    }
    if ref is not None:
        both = finite & torch.isfinite(ref.double().cpu())
        diff = (ref.double().cpu() - lp)[both]
        out[f"NLLGapToOracle{prefix}"] = float(diff.mean()) if diff.numel() else None
        out[f"NLLGapSE{prefix}"] = (
            float(diff.std() / math.sqrt(diff.numel())) if diff.numel() > 1 else None
        )
    return out


def _score_set(pred: JointPredictive, b: Budget) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if pred.has_latent:
        out["Latent"] = LatentScore()
    if pred.has_density:
        out["HPD"] = HPDScore(b.hpd_samples)
        out["Density"] = DensityScore()
    out["Mahalanobis"] = MahalanobisScore()
    out["MaxResidual"] = MaxResidualScore()
    out["SampleBall"] = SampleBallScore(b.ball_samples)
    return out


def default_score(pred: JointPredictive, missing: bool) -> str:
    """The score ``JointRegressor.region`` would use for this predictive."""
    if missing:
        return "Mahalanobis"
    if pred.has_latent:
        return "Latent"
    if pred.has_density:
        return "HPD"
    return "SampleBall"


def _volume(region: Any, n_samples: int) -> tuple[float | None, float | None, float]:
    # A region calibrated with missing targets by a score whose values depend on how many
    # targets are observed (density, max residual) has no set of complete rows: the library
    # refuses its volume, and none is reported.
    if not getattr(region, "covers_complete_rows", True):
        return None, None, 1.0
    est, se = region.log_volume(n_samples)
    est, se = est.double().cpu(), se.double().cpu()
    finite = torch.isfinite(est)
    n_ok = int(finite.sum())
    if not n_ok:
        return None, None, 1.0
    mc_se = torch.nan_to_num(se[finite], nan=0.0)
    return (
        float(est[finite].mean()),
        float(mc_se.square().sum().sqrt() / n_ok),
        float(1.0 - finite.double().mean()),
    )


def _region_block(
    ctx: _Ctx, fitted: _Fitted, pred_test: JointPredictive, y_test: Tensor
) -> tuple[dict[str, Any], Tensor]:
    """Coverage and log-volume per score; returns the default score's coverage indicators."""
    b, dev = ctx.budget, ctx.dev
    cal, test = ctx.data["cal"], ctx.data["test"]
    missing = ctx.missing
    pred_cal = fitted.make(cal["x"])
    y_cal = _t(np.nan_to_num(cal["y"]), dev)
    m_cal = torch.as_tensor(cal["mask"]).to(dev)
    y_obs = _t(np.nan_to_num(test["y"]), dev)
    m_test = torch.as_tensor(test["mask"]).to(dev)
    keep = _complete(cal)
    pred_cal_complete = fitted.make(cal["x"][keep]) if missing else pred_cal
    y_cal_complete = y_cal[torch.as_tensor(keep).to(dev)] if missing else y_cal
    out: dict[str, Any] = {}
    default = default_score(pred_test, missing)
    covered_default: Tensor | None = None
    covered_default_masked: Tensor | None = None
    for name, score in _score_set(pred_test, b).items():
        # Complete rows: calibrated on the complete calibration rows, scored on the complete
        # test truth (the guarantee for complete rows; under MCAR also for every row's truth).
        conf = JointConformal(score, ALPHA).calibrate(pred_cal_complete, y_cal_complete)
        region = conf.region(pred_test)
        covered = region.contains(y_test)
        out[f"Coverage90_{name}"] = float(covered.double().mean())
        lv, lv_se, inf_frac = _volume(region, b.volume_samples)
        out[f"LogVolume90_{name}"] = lv
        out[f"LogVolume90SE_{name}"] = lv_se
        if inf_frac > 0:
            out[f"LogVolume90InfFrac_{name}"] = inf_frac
        if name == default:
            covered_default = covered.cpu()
        use_mask = (
            missing and score.supports_mask and (name != "Density" or pred_test.exact_marginals)
        )
        if use_mask:
            # Same missingness mechanism: masked calibration on every calibration row, scored
            # on the observed test entries.
            masked = JointConformal(score, ALPHA).calibrate(pred_cal, y_cal, mask=m_cal)
            region_m = masked.region(pred_test)
            covered_m = region_m.contains(y_obs, mask=m_test)
            out[f"Coverage90Masked_{name}"] = float(covered_m.double().mean())
            out[f"LogVolume90Masked_{name}"] = _volume(region_m, b.volume_samples)[0]
            if name == default:
                covered_default_masked = covered_m.cpu()
    assert covered_default is not None
    out["DefaultScore"] = default
    out["NCal"] = int(pred_cal.batch_size)
    out["NCalComplete"] = int(pred_cal_complete.batch_size)
    x_test = torch.as_tensor(test["x"], dtype=torch.float64)
    slab = worst_slab_coverage(
        x_test, covered_default, n_directions=b.slab_directions, seed=int(ctx.cfg.seed)
    )
    out["WorstSlabCoverage90"] = float(slab.coverage)
    out["WorstSlabCoverage90SE"] = float(slab.standard_error)
    gap = conditional_coverage_gap(x_test, covered_default, ALPHA, seed=int(ctx.cfg.seed))
    out["CondCoverageGap"] = float(gap.brier)
    out["CondCoverageGapSE"] = float(gap.brier_se)
    out["CondCoverageGapP"] = float(gap.p_value)
    if missing and covered_default_masked is not None:
        by_mask = coverage_by_mask(covered_default_masked, m_test.cpu())
        big = by_mask.counts >= 20
        cov = by_mask.coverage[big]
        out["CoverageByMaskMin"] = float(cov.min()) if cov.numel() else None
        out["CoverageByMaskMax"] = float(cov.max()) if cov.numel() else None
        out["NMaskPatterns"] = int(by_mask.counts.numel())
        out["CoverageByMaskTable"] = "; ".join(
            f"{''.join('1' if v else '0' for v in pat.tolist())}:{float(c):.3f}(n={int(k)})"
            for pat, c, k in zip(by_mask.patterns, by_mask.coverage, by_mask.counts, strict=True)
        )
    return out, covered_default


def _moments(pred: JointPredictive) -> tuple[Tensor, Tensor]:
    return pred.mean().double(), pred.covariance().double()


def _interest_block(
    ctx: _Ctx, fitted: _Fitted, pred_test: JointPredictive, y_test: Tensor
) -> dict[str, Any]:
    """Nuisance marginalisation: densities, regions and conditioning for targets 0 and 1."""
    assert ctx.design is not None
    b, dev = ctx.budget, ctx.dev
    dims = list(INTEREST)
    nuis = [j for j in range(ctx.d) if j not in dims]
    test, cal = ctx.data["test"], ctx.data["cal"]
    oracle = oracle_predictive(ctx.design, test["x"], dev)
    assert isinstance(oracle, GaussianJoint)
    y_i = y_test[:, dims]
    ref = oracle.marginal(dims).log_prob(y_i)
    out: dict[str, Any] = {}
    marg = pred_test.marginal(dims)
    out["InterestMarginalHasDensity"] = bool(marg.has_density)
    inner = marg
    while isinstance(inner, AffineJoint):
        inner = inner.base
    # Heads with exact masked densities (mixture, stacked mixtures) marginalise through the mask.
    out["InterestMarginalMasked"] = isinstance(inner, MaskedMarginalJoint)
    if marg.has_density:
        out.update(_nll_block(marg.log_prob(y_i), ref, "_interest"))
    if pred_test.exact_marginals:
        mask = torch.zeros(y_test.shape, dtype=torch.bool, device=dev)
        mask[:, dims] = True
        out.update(_nll_block(pred_test.log_prob(y_test, mask), ref, "_interest_masked"))
    # Region on the marginal (default score) and the direct / projected Mahalanobis ellipses.
    y_cal = _t(cal["y_full"], dev)
    pred_cal = fitted.make(cal["x"])
    cal_marg = pred_cal.marginal(dims)
    name = default_score(marg, False)
    score = _score_set(marg, b)[name]
    region = JointConformal(score, ALPHA).calibrate(cal_marg, y_cal[:, dims]).region(marg)
    out["InterestScore"] = name
    out["Coverage90_interest"] = float(region.contains(y_i).double().mean())
    out["LogVolume90_interest"], out["LogVolume90SE_interest"], _ = _volume(
        region, b.volume_samples
    )
    maha = JointConformal(MahalanobisScore(), ALPHA).calibrate(cal_marg, y_cal[:, dims])
    direct = maha.region(marg)
    out["Coverage90_interest_Mahalanobis"] = float(direct.contains(y_i).double().mean())
    out["LogVolume90_interest_Mahalanobis"] = _volume(direct, b.volume_samples)[0]
    joint = JointConformal(MahalanobisScore(), ALPHA).calibrate(pred_cal, y_cal)
    radius = joint.thresholds_.reshape(-1)[0].double().cpu()
    mean, cov = _moments(pred_test)
    m_i, c_ii = mean[:, dims].cpu(), cov[:, dims][:, :, dims].cpu()
    chol = torch.linalg.cholesky(c_ii)
    resid = (y_i.double().cpu() - m_i).unsqueeze(-1)
    dist = torch.linalg.solve_triangular(chol, resid, upper=False).squeeze(-1).norm(dim=-1)
    k = len(dims)
    log_ball = 0.5 * k * math.log(math.pi) - math.lgamma(0.5 * k + 1.0)
    half_log_det = chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    out["ProjCoverage90_interest"] = float((dist <= radius).double().mean())
    out["ProjLogVolume90_interest"] = float((log_ball + k * radius.log() + half_log_det).mean())
    if fitted.gaussian:
        g = GaussianJoint.from_covariance(mean, cov)
        g_ref = GaussianJoint.from_covariance(oracle.loc.double(), oracle.covariance().double())
        given = y_test[:, nuis].double()
        lp = g.condition(nuis, given).log_prob(y_i.double())
        ref_c = g_ref.condition(nuis, given).log_prob(y_i.double())
        out.update(_nll_block(lp, ref_c, "Cond_interest"))
    if fitted.model is not None:
        reg = fitted.model.region(test["x"], interest=dims)
        out["RegionCoverage90_interest"] = float(reg.contains(y_i).double().mean())
        out["RegionLogVolume90_interest"] = _volume(reg, b.volume_samples)[0]
    return out


def evaluate_row(ctx: _Ctx, fitted: _Fitted) -> dict[str, Any]:
    """All metrics of one fitted row on the test split."""
    dev, b = ctx.dev, ctx.budget
    test = ctx.data["test"]
    y = _t(test["y_full"], dev)
    pred = fitted.make(test["x"])
    out: dict[str, Any] = {
        "HasDensity": bool(pred.has_density),
        "HasLatent": bool(pred.has_latent),
        "ExactMarginals": bool(pred.exact_marginals),
    }
    lp_np = np.full(len(y), np.nan)
    with torch.no_grad():
        if pred.has_density:
            lp = pred.log_prob(y)
            out.update(_nll_block(lp, ctx.oracle_lp))
            lp_np = lp.double().cpu().numpy()
        draws = pred.sample(ctx.n_draws)
        y_np = y.double().cpu().numpy()
        scores = draw_scores(y_np, draws.double().cpu().numpy(), lp_np, None)
        out.update(
            {
                "ES": scores["ES"],
                "VS": scores["VS"],
                "CRPS": scores["CRPS"],
                "PIT_KS": scores["PIT_KS"],
                "DrawFailureRate": scores["FailureRate"],
                "NDraws": ctx.n_draws,
            }
        )
        out["DependenceErr"] = float(dependence_error(draws, y).frobenius)
        pre = prerank_histograms(draws, y, seed=int(ctx.cfg.seed))
        idx = int(pre.p_values_holm.argmin())
        out["PreRankMinHolmP"] = float(pre.p_values_holm[idx])
        out["PreRankMin"] = pre.names[idx]
        if pred.has_density:
            hpd = hpd_calibration(pred.hpd_level(y, n_samples=b.hpd_samples))
            out["HPD_KS"] = float(hpd.ks_statistic)
            out["HPD_KS_p"] = float(hpd.p_value)
        if pred.has_latent:
            out["LatentCalErr"] = float(latent_calibration_error(pred, y))
        if fitted.gaussian:
            mean, cov = _moments(pred)
            try:
                nees = nees_consistency(mean, cov, y.double())
            except ValueError as exc:  # recorded, not hidden: the tests fail on it
                out["NEES"] = None
                out["NEESVerdict"] = f"failed: {type(exc).__name__}: {exc}"
            else:
                out["NEES"] = float(nees.statistic)
                out["NEESVerdict"] = nees.verdict
        regions, _ = _region_block(ctx, fitted, pred, y)
        out.update(regions)
        if fitted.model is not None:
            reg = fitted.model.region(test["x"])
            out["RegionScore"] = type(reg.score).__name__
            out["RegionCoverage90"] = float(reg.contains(y).double().mean())
            out["RegionLogVolume90"] = _volume(reg, b.volume_samples)[0]
            if ctx.missing:
                # Same-mechanism guarantee: the estimator's masked calibration (mask_region).
                y_obs = _t(np.nan_to_num(test["y"]), dev)
                m_obs = torch.as_tensor(test["mask"]).to(dev)
                out["RegionCoverage90Masked"] = float(
                    reg.contains(y_obs, mask=m_obs).double().mean()
                )
        if ctx.design is not None and ctx.design.kind == "nuisance":
            out.update(_interest_block(ctx, fitted, pred, y))
    return out


# ---------------------------------------------------------- weighted / groups
def weighted_group_check(ctx: _Ctx) -> dict[str, Any]:
    """Weighted conformal under a known covariate shift and Mondrian groups."""
    fitted = _unconditional(ctx)
    dev = ctx.dev
    cal, test, shifted = ctx.data["cal"], ctx.data["test"], ctx.data["test_shift"]
    y_cal, y_test, y_shift = (_t(p["y_full"], dev) for p in (cal, test, shifted))

    def ratio(x: np.ndarray) -> Tensor:
        return torch.as_tensor(np.exp(SHIFT * x[:, 0] - 0.5 * SHIFT**2), dtype=torch.float64)

    def groups(x: np.ndarray) -> Tensor:
        return torch.as_tensor((x[:, 0] > 0).astype(np.int64))

    pc, pt, ps = fitted.make(cal["x"]), fitted.make(test["x"]), fitted.make(shifted["x"])
    plain = JointConformal(MahalanobisScore(), ALPHA).calibrate(pc, y_cal)
    w_cal = ratio(cal["x"])
    weighted = JointConformal(MahalanobisScore(), ALPHA).calibrate(pc, y_cal, weights=w_cal)
    mondrian = JointConformal(MahalanobisScore(), ALPHA).calibrate(
        pc, y_cal, groups=groups(cal["x"])
    )
    out: dict[str, Any] = {
        "Coverage90_test_unweighted": float(plain.region(pt).contains(y_test).double().mean()),
        "Coverage90_shift_unweighted": float(plain.region(ps).contains(y_shift).double().mean()),
    }
    region_w = weighted.region(ps, test_weights=ratio(shifted["x"]))
    out["Coverage90_shift_weighted"] = float(region_w.contains(y_shift).double().mean())
    out["LogVolume90_shift_unweighted"] = _volume(plain.region(ps), 1)[0]
    out["LogVolume90_shift_weighted"], _, inf_frac = _volume(region_w, 1)
    out["LogVolume90InfFrac_shift_weighted"] = inf_frac
    out["CalWeightESS"] = float(w_cal.sum() ** 2 / w_cal.square().sum())
    g_test = groups(test["x"])
    in_plain = plain.region(pt).contains(y_test).cpu()
    in_mondrian = mondrian.region(pt, groups=g_test).contains(y_test).cpu()
    for g in (0, 1):
        sel = g_test == g
        out[f"Coverage90_group{g}_unweighted"] = float(in_plain[sel].double().mean())
        out[f"Coverage90_group{g}_mondrian"] = float(in_mondrian[sel].double().mean())
        out[f"NTest_group{g}"] = int(sel.sum())
    out["NTestShift"] = len(shifted["x"])
    return out


# -------------------------------------------------------------------- rows
# ``location="mse"`` rows: a cross-fitted point model first, the head on its residuals.
LOCATION_PREFIX = "loc_"
LOCATION_HEADS = ("auto", "gaussian", "flow", "sklar")
LOCATION_ROWS = tuple(f"tr_JointRegressor_{LOCATION_PREFIX}{m}" for m in LOCATION_HEADS)
_TR = [
    *(
        f"tr_JointRegressor_{m}"
        for m in ("auto", "gaussian", "mixture", "flow", "sklar", "energy", "cv5")
    ),
    *LOCATION_ROWS,
]
# The cross-fitted row is for small samples: five fold models, five times the scoring work.
CV_ROW = "tr_JointRegressor_cv5"
CV_MAX_TRAIN = 1000
_LADDER = [f"ladder_{r}" for r in _RUNGS]
_ADAPTERS = [
    "adapter_GaussianMarginals",
    "adapter_BinnedMarginals",
    "adapter_SampleMarginals",
    "adapter_MixtureMarginals",
    "adapter_DensityEnsemble",
    "adapter_CopulaSpline",
]
_SLS = "region_SLS"
_RECAL = ["recal_None", "recal_Scale", "recal_Latent", "recal_Marginal"]
_BASELINES = ["baseline_UnconditionalGaussian", "torch_MVN_MLP", "ngboost_MVN", "engression"]
_CHECK = "check_WeightedGroupConformal"
_REAL_METHODS = [*_TR, *_LADDER, *_ADAPTERS, *_RECAL, *_BASELINES, _SLS]
_SYNTHETIC_METHODS = ["oracle_truth", *_REAL_METHODS, _CHECK]

_LIBRARY = {
    "oracle_truth": "reference",
    "baseline_UnconditionalGaussian": "reference",
    "ngboost_MVN": "ngboost",
    "engression": "engression",
    "torch_MVN_MLP": "torch",
    "ladder_VineCopula": "pyvinecopulib",
}

_NOTES = {
    "oracle_truth": "the true conditional density of the design (reference)",
    "baseline_UnconditionalGaussian": "one Gaussian fitted to the training targets, x ignored",
    _CHECK: (
        "unconditional Gaussian + MahalanobisScore: plain vs likelihood-ratio weighted split "
        f"conformal under a +{SHIFT} shift of feature 0, and Mondrian groups = sign(feature 0)"
    ),
}


# Rows that draw from a conditional flow for their Monte Carlo moments, HPD levels and
# volumes: the slow ones at full size (job splitting, see METHODS_ENV).
FLOW_SAMPLED = (
    "tr_JointRegressor_auto",
    "tr_JointRegressor_flow",
    "tr_JointRegressor_sklar",
    "tr_JointRegressor_cv5",
    "tr_JointRegressor_loc_auto",
    "tr_JointRegressor_loc_flow",
    "tr_JointRegressor_loc_sklar",
    "ladder_FlowDependence",
    "adapter_DensityEnsemble",
)
# Job splitting for full-size runs: a comma-separated list of methods, or the groups
# "flow" (FLOW_SAMPLED) and "fast" (every other method), restricts the rows of a run.
METHODS_ENV = "TORCHREGRESS_JOINT_METHODS"
# Optional cap on the test rows (all test metrics of the run use the first N rows).
MAX_TEST_ENV = "TORCHREGRESS_JOINT_MAX_TEST"


def methods_for(dataset: str) -> list[str]:
    methods = list(_SYNTHETIC_METHODS) if dataset in DESIGNS else list(_REAL_METHODS)
    wanted = {m.strip() for m in os.environ.get(METHODS_ENV, "").split(",") if m.strip()}
    if not wanted:
        return methods
    if "flow" in wanted:
        wanted |= set(FLOW_SAMPLED)
    if "fast" in wanted:
        wanted |= {m for m in methods if m not in FLOW_SAMPLED}
    return [m for m in methods if m in wanted]


def _cap_test(data: dict[str, Any]) -> int | None:
    cap = int(os.environ.get(MAX_TEST_ENV, "0") or 0)
    if cap <= 0:
        return None
    for part in ("test", "test_shift"):
        if part in data:
            data[part] = {k: v[:cap] for k, v in data[part].items()}
    return cap


def _fit(ctx: _Ctx, method: str) -> _Fitted:
    if method == "oracle_truth":
        assert ctx.design is not None
        design, dev = ctx.design, ctx.dev

        def make(x: np.ndarray) -> JointPredictive:
            return oracle_predictive(design, x, dev)

        gaussian = design.kind in ("gauss_xcorr", "nuisance")
        return _Fitted(make, gaussian=gaussian, notes=_NOTES[method])
    if method in _TR:
        return _fit_regressor(ctx, method.removeprefix("tr_JointRegressor_"))
    if method in _LADDER:
        return _ladder_row(ctx, method.removeprefix("ladder_"))
    if method == "adapter_DensityEnsemble":
        return _density_ensemble(ctx)
    if method == "adapter_CopulaSpline":
        return _copula_spline(ctx)
    if method == "adapter_MixtureMarginals":
        return _mixture_marginals_row(ctx)
    if method in _ADAPTERS:
        return _adapter_row(ctx, method)
    if method in _RECAL:
        return _recal_row(ctx, method)
    if method == "baseline_UnconditionalGaussian":
        return _unconditional(ctx)
    if method == "torch_MVN_MLP":
        return _torch_mvn(ctx)
    if method == "ngboost_MVN":
        return _ngboost(ctx)
    if method == "engression":
        return _engression(ctx)
    raise ValueError(f"unknown joint_regression method {method!r}")


class JointRegressionSuite(HarnessRunner):
    """``torchregress.joint`` estimator, ladder, recalibration and regions against an oracle."""

    @property
    def name(self) -> str:
        return "joint_regression"

    @property
    def description(self) -> str:
        return (
            "Joint multi-target predictive distributions (torchregress.joint): JointRegressor "
            "methods, Sklar dependence ladder, marginal adapters, recalibrators and conformal "
            "region scores vs the true density, an unconditional Gaussian, a torch MVN MLP, "
            "ngboost MVN and engression"
        )

    @property
    def supported_datasets(self) -> list[str]:
        return [*DESIGNS, *REAL_DATASETS]

    def methods(self) -> list[str]:
        return list(_SYNTHETIC_METHODS)

    def library_name(self, method: str) -> str:
        return _LIBRARY.get(method, "torchregress")

    def library_version(self, method: str) -> str:
        library = self.library_name(method)
        if library == "reference":
            return ""
        if library == "torch":
            return str(torch.__version__)
        return _version(library)

    def method_notes(self, method: str) -> str:
        if method in _NOTES:
            return _NOTES[method]
        if method == CV_ROW:
            return "JointRegressor(cv=5): cross-fitted fold models and a cross-conformal region"
        if method in LOCATION_ROWS:
            head = method.removeprefix("tr_JointRegressor_" + LOCATION_PREFIX)
            return (
                f"JointRegressor(method={head!r}, location='mse'): cross-fitted point model, "
                "the head on its residuals"
            )
        if method in _TR:
            return f"JointRegressor(method={method.removeprefix('tr_JointRegressor_')!r})"
        if method in _LADDER:
            return f"Sklar ladder rung {method.removeprefix('ladder_')} on shared marginals"
        if method == "adapter_DensityEnsemble":
            return "DensityEnsemble of conditional flows through ConditionalModelJoint"
        if method == "adapter_CopulaSpline":
            return "GaussianCopulaSplineHead through as_joint (CopulaSplineJoint)"
        if method == _SLS:
            return "SLSLoss + SLSConformal region through as_joint (SLSRegion)"
        if method in _ADAPTERS:
            return f"marginal adapter {method.removeprefix('adapter_')} + GaussianCopula"
        if method in _RECAL:
            return f"over-confident Gaussian head, recalibrator {method.removeprefix('recal_')}"
        return {
            "torch_MVN_MLP": "MLP + torch.distributions.MultivariateNormal NLL",
            "ngboost_MVN": "ngboost NGBRegressor with MultivariateNormal",
            "engression": "engression generative regression (draws only)",
        }.get(method, "")

    def _row(self, ctx: _Ctx, method: str) -> dict[str, Any]:
        if method == _SLS:
            return sls_region_row(ctx)
        if method == _CHECK:
            t0 = perf_counter()
            out = weighted_group_check(ctx)
            return {**out, "train_s": 0.0, "eval_s": perf_counter() - t0}
        if method == CV_ROW and len(ctx.data["train"]["x"]) > CV_MAX_TRAIN:
            return {
                "train_s": None,
                "eval_s": None,
                "_skip": f"skipped: the cross-fitted row runs on at most {CV_MAX_TRAIN} training "
                f"rows ({len(ctx.data['train']['x'])} here); it is meant for small samples",
            }
        if method == "ngboost_MVN" and ctx.d > NGBOOST_MAX_D:
            return {
                "train_s": None,
                "eval_s": None,
                "_skip": f"skipped: ngboost MVN fits d + d(d+1)/2 = "
                f"{ctx.d + ctx.d * (ctx.d + 1) // 2} base learners per round; run up to d = "
                f"{NGBOOST_MAX_D}",
            }
        t0 = perf_counter()
        fitted = _fit(ctx, method)
        train_s = perf_counter() - t0
        train_s = float(fitted.info.pop("_train_s", train_s))
        t1 = perf_counter()
        metrics = evaluate_row(ctx, fitted)
        return {
            **metrics,
            **fitted.info,
            "train_s": train_s,
            "eval_s": perf_counter() - t1,
            "_notes": fitted.notes,
        }

    def run(
        self,
        dataset_name: str = "",
        config: HarnessConfig | None = None,
        splits: dict[str, np.ndarray] | None = None,
        *,
        scenario_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Generate (or load) the dataset and return one row per method."""
        del splits, scenario_name
        cfg = config or HarnessConfig()
        design = DESIGNS.get(dataset_name)
        failed = {"NLL": None, "ES": None, "train_s": None, "eval_s": None}
        source, fallback = _SOURCE, False
        try:
            if design is not None:
                data: dict[str, Any] = make_data(design, cfg)
            elif dataset_name in REAL_DATASETS:
                data = load_real(dataset_name, cfg)
                source = data["_meta"]["source"] or dataset_name
                fallback = data["_meta"]["synthetic_fallback"]
            else:
                raise ValueError(f"unknown dataset {dataset_name!r}")
        except Exception as exc:  # noqa: BLE001 — report the dataset failure on every row
            note = f"failed: {type(exc).__name__}: {exc}"
            return [
                {
                    "Method": f"{self.name}/{m}",
                    "Library": self.library_name(m),
                    "Dataset": dataset_name,
                    "Suite": self.name,
                    **failed,
                    "Notes": note,
                }
                for m in methods_for(dataset_name)
            ]
        test_cap = _cap_test(data)
        budget = budget_for(cfg, len(data["train"]["x"]))
        ctx = _Ctx(dataset_name, design, data, cfg, budget, _device())
        if design is not None:
            # The oracle density of the test rows, so a run without the oracle_truth row
            # (a job split) still reports NLLGapToOracle.
            oracle = oracle_predictive(design, data["test"]["x"], ctx.dev)
            with torch.no_grad():
                ctx.oracle_lp = oracle.log_prob(_t(data["test"]["y_full"], ctx.dev)).cpu()
        rows: list[dict[str, Any]] = []
        for method in methods_for(dataset_name):
            set_harness_seed(cfg.seed)
            base = {
                "Method": f"{self.name}/{method}",
                "Library": self.library_name(method),
                "LibraryVersion": self.library_version(method),
                "Dataset": dataset_name,
                "Suite": self.name,
                "SourceURL": source,
                "SyntheticFallback": fallback,
                "Device": str(ctx.dev),
                "NTrain": len(data["train"]["x"]),
                "NTest": len(data["test"]["x"]),
                "NTargets": ctx.d,
            }
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    metrics = self._row(ctx, method)
                if test_cap is not None:
                    metrics["TestCap"] = test_cap
                skip = metrics.pop("_skip", None)
                note = skip or metrics.pop("_notes", None) or self.method_notes(method)
                seen = sorted(
                    {str(w.message) for w in caught if w.category is not DeprecationWarning}
                )
                if seen:
                    note += " | warnings: " + "; ".join(seen)[:500]
                rows.append({**base, **metrics, "Notes": note})
            except Exception as exc:  # noqa: BLE001 — one method failing must not drop the rest
                rows.append({**base, **failed, "Notes": f"failed: {type(exc).__name__}: {exc}"})
        return rows

    # HarnessRunner abstract surface (unused: custom run drives everything).
    def fit(self, method: str, splits: dict[str, np.ndarray], config: HarnessConfig) -> Any:
        raise NotImplementedError("joint_regression uses custom run()")

    def predict(
        self, method: str, model_state: Any, X_test: np.ndarray, config: HarnessConfig
    ) -> dict[str, np.ndarray]:
        raise NotImplementedError("joint_regression uses custom run()")

    def evaluate(
        self,
        method: str,
        predictions: dict[str, np.ndarray],
        y_test: np.ndarray,
        config: HarnessConfig,
    ) -> dict[str, float]:
        raise NotImplementedError("joint_regression uses custom run()")

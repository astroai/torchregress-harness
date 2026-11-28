"""Joint multi-target regression on real images through ``torchregress.joint``.

Two routes from images into the joint API, each scored like the tabular
``joint_regression`` suite (same score functions, same region code), with
independent-targets and unconditional baselines.

Datasets (staged on /arc by ``scripts/skaha_stage_image_joint.sh``; the
loaders in ``harness.datasets`` have no synthetic fallback):

* ``camels_mtot`` -- CAMELS Multifield IllustrisTNG LH total-mass maps
  (256 px, 1000 simulations x 15 maps). Six targets: ``Omega_m`` and
  ``sigma_8`` are the targets of interest, the four log10 feedback
  parameters the nuisance targets. Every split is by simulation (100 test
  simulations, 100 recalibration and 100 calibration simulations carved from
  the training ones).
* ``gz_decals5`` -- Galaxy Zoo DECaLS GZD-5 vote fractions (8 targets) on
  the Zenodo part-1 images at 128 px, galaxies with at least 20
  smooth-or-featured votes. A fraction is missing where its question got
  fewer than 10 votes: the decision tree asks the deeper questions only
  after some answers, so about three rows in four miss at least one target
  (real, structured missingness, the same mechanism in every split).
* ``galaxiesml_joint`` -- GalaxiesML 5-band 64 px HSC cutouts (published
  splits, 40,000 / 4,000 / 4,000 rows sampled in contiguous blocks; the
  validation rows are split into recalibration and calibration halves).
  Five correlated targets: spectroscopic redshift (the target of interest),
  i-band magnitude, log10 half-light radius, Sersic index, ellipticity (the
  structural entries are missing where Source Extractor failed, < 1%).
* ``image_joint_toy`` -- in-suite synthetic images (one-channel Gaussian
  blobs, 24 px) whose four correlated targets drive the blob's amplitude,
  size and shape plus one target the image does not show; 20% of targets 2
  and 3 missing completely at random; targets 0 and 1 of interest. For the
  tests and smoke runs only: it exercises every row in seconds.

Targets are standardised with the training mean and standard deviation of
each target (observed entries); every density, score and log-volume is in
those units.

Seeds: the test split of a real set is the loader's (fixed, seed 42, unless
``run_all --vary-split`` passes the run seed); the recalibration and
calibration rows carved from the training split (GalaxiesML: the fixed halves
of its validation split), the test cap, every network initialisation and every
Monte Carlo draw follow ``config.seed``.

Rows:

* Route A, frozen embeddings (``embed_*``): a pretrained backbone (DINOv2
  ViT-S/14, ``timm`` ``vit_small_patch14_dinov2.lvd142m``, 224 px input; in
  smoke mode an untrained torchvision ResNet18 at native size) embeds every
  image once (``_backbone_channels`` of the loader map the bands to RGB,
  scaled to [0, 1] by training percentiles, ImageNet normalisation); the
  standardised embeddings are the features of
  ``embed_JointRegressor_{auto,gaussian,mixture,flow,sklar,energy}`` (the
  estimator and its single heads, ``joint_regression`` budget) and of the
  quantile-network marginals of ``embed_Quantile{Independent,GaussianCopula}``
  (``QuantileNetworkEngine`` on the masked targets; a ``GaussianCopula``
  fitted on the normal scores of the complete recalibration rows, or
  independence -- the independent-targets baseline of this route).
  ``embed_JointRegressor_interest`` fits ``JointRegressor("auto")`` on the
  targets of interest alone (datasets with nuisance targets): does modelling
  the nuisance targets jointly help or hurt the marginal of interest?
* Route B, end to end (``cnn_*``): a torchvision ResNet18 trained from
  scratch (input channels adapted, 128-d output, dihedral augmentation,
  AdamW, early stopping on 10% of the training rows) with one head each:
  ``cnn_Gaussian`` (mean and Cholesky factor, masked Gaussian NLL through
  ``GaussianJoint.log_prob(mask=...)``; predictive via
  ``as_joint(MultivariateGaussianLoss(), (mean, cov))``), ``cnn_Flow``
  (``NormalizingFlowLoss`` with a 3-transform NSF on the CNN context, complete
  training rows only; ``as_joint`` -> ``FlowJoint``), ``cnn_Quantile``
  (``MultiQuantileLoss`` on 21 monotone quantiles per target, masked pinball
  loss; ``as_joint(loss, q, dependence=GaussianCopula)`` fitted on the complete
  recalibration rows) and ``cnn_QuantileIndependent`` (the same network with
  independence: the independent-targets baseline of this route), and
  ``cnn_CopulaSpline`` (``GaussianCopulaSplineHead``, exact masked NLL;
  ``as_joint`` -> ``CopulaSplineJoint``).
* ``baseline_UnconditionalGaussian`` -- one Gaussian of the training
  targets (maximum likelihood with missing entries, by EM), the image ignored.

Every row gets split-conformal regions (``JointConformal`` with each
applicable score, calibrated on the calibration split).

Metrics (test split, at most 2,000 rows, ``TORCHREGRESS_IMAGE_JOINT_MAX_TEST``):

* on the complete test rows (all rows unless targets are missing;
  ``NTestComplete``): ``NLL``/``NLLSE``, ``ES``, ``VS`` (p = 0.5), ``CRPS``,
  ``PIT_KS``, ``DependenceErr``, ``PreRankMinHolmP``, ``HPD_KS_p``,
  ``LatentCalErr``, ``NEES`` (Gaussian heads); ``Coverage90_<score>`` and
  ``LogVolume90_<score>`` per score, calibrated on the complete calibration
  rows; ``WorstSlabCoverage90`` and ``CondCoverageGap`` of the default score
  over the first 32 principal components of the frozen embedding (the same
  features for every row); estimator rows add ``RegionCoverage90``;
* with missing targets, on every test row: ``NLLMasked`` (density of the
  observed sub-vector, heads with exact marginals) and
  ``NLLMaskedPerTarget`` (divided by the observed entries), ``CRPSObs``
  (mean CRPS of the observed entries from the joint draws), ``ES_always``
  (energy score of the targets observed in every test row),
  ``Coverage90Masked_<score>`` / ``LogVolume90Masked_<score>`` (mask-aware
  scores, calibrated on the observed entries of every calibration row),
  ``CoverageByMask*`` of the masked Mahalanobis region and, for estimator
  rows, ``RegionCoverage90Masked``;
* with targets of interest: ``NLL_interest`` (``predictive.marginal``),
  ``NLL_interest_masked`` (``log_prob(mask=...)``), ``Coverage90_interest``
  / ``LogVolume90_interest`` (default score on the marginal),
  ``Coverage90_interest_Mahalanobis``, ``ProjCoverage90_interest`` /
  ``ProjLogVolume90_interest`` (projection of the joint Mahalanobis region),
  ``NLLCond_interest`` (Gaussian heads, conditioned on the nuisance targets)
  and, for estimator rows, ``RegionCoverage90_interest``;
* ``train_s``, ``eval_s`` and ``EmbedSeconds`` (Route A, shared).

Job splitting: ``TORCHREGRESS_IMAGE_JOINT_METHODS`` takes a comma-separated
list of methods or the groups ``embed`` and ``cnn`` (baselines run in both).

Caveats:

* No oracle exists on real data; rows are compared with each other and with
  the baselines. NLLs are in standardised target units.
* The conformal guarantee is marginal and needs exchangeable calibration and
  test rows. On ``camels_mtot`` the 15 maps of one simulation share their
  targets, so calibration and test rows are exchangeable at the level of
  simulations, not maps: coverage holds on average over simulations but
  varies more than binomial noise on 1,500 maps suggests.
* On ``gz_decals5`` the complete rows are the galaxies on which volunteers
  disagreed enough for every question to be asked: complete-row metrics
  describe that subset, not the whole set (the masked metrics cover every
  row). The vote fractions are bounded in [0, 1] and often exactly 0 or 1;
  every head here is continuous, so densities at those values are not
  comparable to a discrete-continuous truth.
* Part 1 of the Zenodo images is a slice of the sky by right ascension, not
  a random subset of GZD-5.
* Smoke mode trains for at most 2 epochs: only the plumbing and the
  conformal guarantee are meaningful there.
"""

from __future__ import annotations

import copy
import math
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchregress.joint import (
    CopulaSplineJoint,
    FlowJoint,
    GaussianCopula,
    GaussianJoint,
    JointConformal,
    JointPredictive,
    MahalanobisScore,
    QuantileMarginals,
    QuantileNetworkEngine,
    SklarJoint,
    as_joint,
    conditional_coverage_gap,
    coverage_by_mask,
    dependence_error,
    hpd_calibration,
    latent_calibration_error,
    nees_consistency,
    prerank_histograms,
    worst_slab_coverage,
)
from torchregress.losses import MultiQuantileLoss, MultivariateGaussianLoss
from torchregress.losses.nflows import (
    NormalizingFlowLoss,
    create_flow_model,
    recommended_tail_bound,
)
from torchregress.models import GaussianCopulaSplineHead

from harness.core import set_harness_seed
from harness.runners import HarnessConfig, HarnessRunner
from suites.tabular.density_parity import _scores as draw_scores
from suites.tabular.joint_regression import (
    Budget,
    _Ctx,
    _device,
    _fit_regressor,
    _nll_block,
    _score_set,
    _t,
    _version,
    _volume,
    budget_for,
    default_score,
)

ALPHA = 0.1
TOY = "image_joint_toy"
REAL_DATASETS = ("camels_mtot", "gz_decals5", "galaxiesml_joint")
BACKBONE = "vit_small_patch14_dinov2.lvd142m"
BACKBONE_SIZE = 224
SMOKE_BACKBONE = "resnet18 (torchvision, untrained)"
WSC_DIMS = 32
MAX_TEST = 2000
MAX_TEST_SMOKE = 80
MIN_ROWS = 20  # fewest complete rows a complete-row block is computed on
CNN_WIDTH = 128
QUANTILE_LEVELS = (0.01, *[round(0.05 * k, 2) for k in range(1, 20)], 0.99)
FLOW_TRANSFORMS = 3
COPULA_WIDTH = 128
COPULA_BINS = 8
VAL_FRACTION = 0.1
SPLIT_FRACTION = 0.1  # recalibration and calibration shares of the training split
METHODS_ENV = "TORCHREGRESS_IMAGE_JOINT_METHODS"
MAX_TEST_ENV = "TORCHREGRESS_IMAGE_JOINT_MAX_TEST"
_TOY_SIZES_SMOKE = (240, 60, 80, 80)
_TOY_SIZES_FULL = (4000, 1000, 1000, 2000)
_TOY_PIX = 24
_TOY_MISSING = 0.2
_SOURCE_TOY = "synthetic Gaussian-blob images generated in suites/image/image_joint.py"
_LOADER_SMOKE: dict[str, dict[str, int]] = {
    "camels_mtot": {"n_sims": 20, "img_size": 64},
    "gz_decals5": {"n_samples": 400},
    "galaxiesml_joint": {"n_train": 384, "n_val": 128, "n_test": 128, "block": 32},
}

_EMBED_TR = [
    f"embed_JointRegressor_{m}" for m in ("auto", "gaussian", "mixture", "flow", "sklar", "energy")
]
_EMBED_Q = ["embed_QuantileIndependent", "embed_QuantileGaussianCopula"]
_INTEREST_ROW = "embed_JointRegressor_interest"
_CNN = [
    "cnn_Gaussian",
    "cnn_Flow",
    "cnn_Quantile",
    "cnn_QuantileIndependent",
    "cnn_CopulaSpline",
]
_BASELINE = "baseline_UnconditionalGaussian"
_ALL = [*_EMBED_TR, *_EMBED_Q, _INTEREST_ROW, *_CNN, _BASELINE]

_NOTES = {
    _BASELINE: "one Gaussian of the training targets (maximum likelihood by EM), image ignored",
    _INTEREST_ROW: "JointRegressor('auto') on the frozen embeddings, targets of interest only",
    "embed_QuantileIndependent": (
        "QuantileNetworkEngine marginals on the frozen embeddings, independent targets"
    ),
    "embed_QuantileGaussianCopula": (
        "QuantileNetworkEngine marginals on the frozen embeddings + GaussianCopula fitted on "
        "the complete recalibration rows"
    ),
    "cnn_Gaussian": "ResNet18 end to end, mean + Cholesky head, masked Gaussian NLL; as_joint",
    "cnn_Flow": (
        "ResNet18 end to end, conditional NSF (NormalizingFlowLoss), complete rows; as_joint"
    ),
    "cnn_Quantile": (
        "ResNet18 end to end, 21 monotone quantiles per target (MultiQuantileLoss, masked), "
        "GaussianCopula on the recalibration rows; as_joint"
    ),
    "cnn_QuantileIndependent": "cnn_Quantile's network with independent targets; as_joint",
    "cnn_CopulaSpline": "ResNet18 end to end, GaussianCopulaSplineHead, exact masked NLL; as_joint",
}


# --------------------------------------------------------------------- data
@dataclass
class _Data:
    """Images, standardised targets (``NaN`` = missing) and masks per split."""

    images: dict[str, np.ndarray]
    y: dict[str, np.ndarray]
    names: list[str]
    interest: list[int]
    backbone_channels: list[int]
    source: str
    y_mean: np.ndarray
    y_std: np.ndarray
    synthetic: bool = False
    test_groups: np.ndarray | None = None  # simulation of each test row (camels_mtot)
    train_groups: np.ndarray | None = None  # simulation of each training row (camels_mtot)

    def mask(self, part: str) -> np.ndarray:
        return np.isfinite(self.y[part])

    @property
    def d(self) -> int:
        return int(self.y["train"].shape[1])

    @property
    def missing(self) -> bool:
        return any(not self.mask(p).all() for p in ("train", "recal", "cal", "test"))


def _blobs(u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One-channel Gaussian blobs: amplitude, size and axis ratio from ``u[:, :3]``."""
    n = len(u)
    grid = np.arange(_TOY_PIX, dtype=np.float64) - (_TOY_PIX - 1) / 2
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    amp = np.exp(0.4 * u[:, 0])[:, None, None]
    size = (2.5 * np.exp(0.25 * u[:, 1]))[:, None, None]
    ratio = (0.4 + 0.6 / (1.0 + np.exp(-u[:, 2])))[:, None, None]
    img = amp * np.exp(-0.5 * ((xx / size) ** 2 + (yy / (ratio * size)) ** 2))
    img += 0.05 * rng.normal(size=img.shape)
    return img.reshape(n, 1, _TOY_PIX, _TOY_PIX).astype(np.float32)


def _toy(cfg: HarnessConfig) -> dict[str, Any]:
    rng = np.random.default_rng([int(cfg.seed), 1729])
    corr = np.array(
        [
            [1.0, 0.6, -0.3, 0.5],
            [0.6, 1.0, 0.0, 0.3],
            [-0.3, 0.0, 1.0, 0.0],
            [0.5, 0.3, 0.0, 1.0],
        ]
    )
    chol = np.linalg.cholesky(corr)
    sizes = _TOY_SIZES_SMOKE if cfg.smoke else _TOY_SIZES_FULL
    images: dict[str, np.ndarray] = {}
    ys: dict[str, np.ndarray] = {}
    for part, n in zip(("train", "recal", "cal", "test"), sizes, strict=True):
        u = rng.normal(size=(n, 4)) @ chol.T
        y = u + 0.15 * rng.normal(size=u.shape)
        drop = rng.random(size=(n, 2)) < _TOY_MISSING
        y[:, 2:][drop] = np.nan
        images[part] = _blobs(u, rng)
        ys[part] = y.astype(np.float32)
    return {
        "images": images,
        "y": ys,
        "names": ["log_amplitude", "log_size", "shape", "hidden"],
        "interest": [0, 1],
        "backbone_channels": [0, 0, 0],
        "source": _SOURCE_TOY,
        # Arbitrary blocks of 4 test rows: exercises the cluster-robust coverage errors.
        "test_groups": np.arange(sizes[3]) // 4,
        "train_groups": np.arange(sizes[0]) // 4,
        "synthetic": True,
    }


def _carve(
    n: int, groups: np.ndarray | None, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train / recalibration / calibration rows of the training split (by group if given)."""
    if groups is None:
        perm = rng.permutation(n)
        k = max(25, int(round(SPLIT_FRACTION * n)))
        return perm[2 * k :], perm[:k], perm[k : 2 * k]
    uniq = rng.permutation(np.unique(groups))
    k = max(1, int(round(SPLIT_FRACTION * len(uniq))))
    rec, cal = set(uniq[:k].tolist()), set(uniq[k : 2 * k].tolist())
    in_rec = np.isin(groups, list(rec))
    in_cal = np.isin(groups, list(cal))
    return np.flatnonzero(~in_rec & ~in_cal), np.flatnonzero(in_rec), np.flatnonzero(in_cal)


def _real(name: str, cfg: HarnessConfig, splits: Any = None) -> dict[str, Any]:
    """The loader's splits (as ``tools/run_all.py`` passes them, else loaded here)."""
    from harness.datasets import load_dataset

    if splits is not None and "X_train" in splits:
        s = splits
    else:
        kwargs: dict[str, Any] = {"standardize_targets": False}
        if cfg.smoke:
            kwargs.update(_LOADER_SMOKE[name])
        s = load_dataset(name, **kwargs)
    if s.get("_synthetic_fallback"):
        raise RuntimeError(f"{name}: the loader returned a synthetic proxy")
    rng = np.random.default_rng([int(cfg.seed), 7])
    X, Y = np.asarray(s["X_train"]), np.asarray(s["y_train"], dtype=np.float32)
    images: dict[str, np.ndarray] = {}
    ys: dict[str, np.ndarray] = {}
    train_groups: np.ndarray | None = None
    if "X_val" in s:
        Xv, Yv = np.asarray(s["X_val"]), np.asarray(s["y_val"], dtype=np.float32)
        half = len(Xv) // 2
        images.update(train=X, recal=Xv[:half], cal=Xv[half:])
        ys.update(train=Y, recal=Yv[:half], cal=Yv[half:])
    else:
        groups = s.get("groups_train")
        tr, rec, cal = _carve(len(X), groups, rng)
        for part, rows in (("train", tr), ("recal", rec), ("cal", cal)):
            images[part], ys[part] = X[rows], Y[rows]
        if groups is not None:
            train_groups = np.asarray(groups)[tr]
    images["test"] = np.asarray(s["X_test"])
    ys["test"] = np.asarray(s["y_test"], dtype=np.float32)
    return {
        "images": images,
        "y": ys,
        "names": list(s.get("_target_names", [])),
        "interest": list(s.get("_interest", [])),
        "backbone_channels": list(s.get("_backbone_channels", [0, 0, 0])),
        "source": str(s.get("_source_url", name)),
        "synthetic": False,
        "test_groups": None if s.get("groups_test") is None else np.asarray(s["groups_test"]),
        "train_groups": train_groups,
    }


def _cap_test(raw: dict[str, Any], cfg: HarnessConfig) -> int:
    cap = int(os.environ.get(MAX_TEST_ENV, "0") or 0) or (MAX_TEST_SMOKE if cfg.smoke else MAX_TEST)
    n = len(raw["images"]["test"])
    if n > cap:
        keep = np.sort(np.random.default_rng([int(cfg.seed), 11]).choice(n, cap, replace=False))
        raw["images"]["test"] = raw["images"]["test"][keep]
        raw["y"]["test"] = raw["y"]["test"][keep]
        if raw.get("test_groups") is not None:
            raw["test_groups"] = raw["test_groups"][keep]
    return cap


def load_data(name: str, cfg: HarnessConfig, splits: Any = None) -> _Data:
    """The four splits of ``name`` with targets standardised by the training split.

    Real sets keep the loader's test split (fixed unless ``run_all --vary-split``
    passes a seed); the recalibration and calibration rows, the test cap and every
    model follow ``cfg.seed``.
    """
    raw = _toy(cfg) if name == TOY else _real(name, cfg, splits)
    _cap_test(raw, cfg)
    y_tr = raw["y"]["train"].astype(np.float64)
    mean, std = np.nanmean(y_tr, axis=0), np.nanstd(y_tr, axis=0) + 1e-6
    ys = {p: ((v - mean) / std).astype(np.float32) for p, v in raw["y"].items()}
    return _Data(
        images=raw["images"],
        y=ys,
        names=raw["names"] or [f"y{j}" for j in range(y_tr.shape[1])],
        interest=raw["interest"],
        backbone_channels=raw["backbone_channels"],
        source=raw["source"],
        y_mean=mean,
        y_std=std,
        synthetic=raw["synthetic"],
        test_groups=raw.get("test_groups"),
        train_groups=raw.get("train_groups"),
    )


# ------------------------------------------------------------ image tensors
def _as_float(batch: np.ndarray) -> Tensor:
    x = torch.from_numpy(np.ascontiguousarray(batch))
    return x.float().div_(255.0) if x.dtype == torch.uint8 else x.float()


@dataclass
class _Ctx2:
    """Everything one dataset's rows share."""

    name: str
    data: _Data
    cfg: HarnessConfig
    budget: Budget
    dev: torch.device
    feats: dict[str, np.ndarray] = field(default_factory=dict)
    wsc: dict[str, np.ndarray] = field(default_factory=dict)
    embed_s: float = 0.0
    backbone: str = ""
    cache: dict[str, Any] = field(default_factory=dict)

    @property
    def n_draws(self) -> int:
        return self.budget.n_draws

    @property
    def seed(self) -> int:
        return int(self.cfg.seed)


# ---------------------------------------------------------------- Route A
def _backbone(cfg: HarnessConfig, dev: torch.device) -> tuple[nn.Module, int | None, str]:
    """(model, input size or None for native, description)."""
    if cfg.smoke:
        from torchvision.models import resnet18

        net = resnet18(weights=None)
        net.fc = nn.Identity()  # type: ignore[assignment]
        return net.eval().to(dev), None, SMOKE_BACKBONE
    import timm

    net = timm.create_model(BACKBONE, pretrained=True, num_classes=0, img_size=BACKBONE_SIZE)
    return net.eval().to(dev), BACKBONE_SIZE, f"timm {BACKBONE} (frozen, {BACKBONE_SIZE} px)"


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def embed(ctx: _Ctx2) -> None:
    """Frozen-backbone features of every split, standardised, plus 32 PCA directions."""
    data, dev = ctx.data, ctx.dev
    t0 = perf_counter()
    net, size, desc = _backbone(ctx.cfg, dev)
    channels = list(data.backbone_channels)
    sample = _as_float(data.images["train"][:2048])[:, channels]
    if data.images["train"].dtype == np.uint8:
        lo = torch.zeros(1, 3, 1, 1)
        hi = torch.ones(1, 3, 1, 1)
    else:
        flat = sample.transpose(0, 1).reshape(3, -1)
        lo = torch.quantile(flat[:, :: max(1, flat.shape[1] // 200_000)], 0.01, dim=1)
        hi = torch.quantile(flat[:, :: max(1, flat.shape[1] // 200_000)], 0.995, dim=1)
        lo, hi = lo.reshape(1, 3, 1, 1), hi.reshape(1, 3, 1, 1)
    mean = torch.tensor(_IMAGENET_MEAN).reshape(1, 3, 1, 1).to(dev)
    std = torch.tensor(_IMAGENET_STD).reshape(1, 3, 1, 1).to(dev)
    lo, span = lo.to(dev), (hi - lo).clamp_min(1e-6).to(dev)
    feats: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for part, imgs in data.images.items():
            out = []
            for start in range(0, len(imgs), 256):
                x = _as_float(imgs[start : start + 256])[:, channels].to(dev)
                x = ((x - lo) / span).clamp(0.0, 1.0)
                if size is not None and x.shape[-1] != size:
                    x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True)
                out.append(net((x - mean) / std).float().cpu())
            feats[part] = torch.cat(out).numpy()
    mu, sd = feats["train"].mean(0), feats["train"].std(0) + 1e-6
    ctx.feats = {p: ((f - mu) / sd).astype(np.float32) for p, f in feats.items()}
    k = min(WSC_DIMS, ctx.feats["train"].shape[1])
    _, _, vt = np.linalg.svd(ctx.feats["train"][:20000].astype(np.float64), full_matrices=False)
    ctx.wsc = {p: (f @ vt[:k].T).astype(np.float32) for p, f in ctx.feats.items()}
    ctx.embed_s = perf_counter() - t0
    ctx.backbone = desc


@dataclass
class _Fitted:
    """A fitted row: ``make(part, rows)`` is the predictive of those rows of a split."""

    make: Callable[[str, np.ndarray | None], JointPredictive]
    gaussian: bool = False
    info: dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    model: Any = None  # a JointRegressor: its own regions
    inputs: Callable[[str, np.ndarray | None], np.ndarray] | None = None
    dims: list[int] | None = None  # the targets a sub-model predicts (interest-only rows)


def _rows(a: Any, rows: np.ndarray | None) -> Any:
    return a if rows is None else a[rows]


def _tab_ctx(ctx: _Ctx2, dims: list[int] | None = None) -> _Ctx:
    y = ctx.data.y["train"] if dims is None else ctx.data.y["train"][:, dims]
    part = {"x": ctx.feats["train"], "y": y, "mask": np.isfinite(y), "y_full": y}
    return _Ctx(ctx.name, None, {"train": part}, ctx.cfg, ctx.budget, ctx.dev)


def _embed_regressor(ctx: _Ctx2, method: str, dims: list[int] | None = None) -> _Fitted:
    tab = _fit_regressor(_tab_ctx(ctx, dims), method)
    feats = ctx.feats

    def make(part: str, rows: np.ndarray | None) -> JointPredictive:
        return tab.make(_rows(feats[part], rows))

    def inputs(part: str, rows: np.ndarray | None) -> np.ndarray:
        return _rows(feats[part], rows)

    info = {**tab.info, "EmbedSeconds": round(ctx.embed_s, 2), "Backbone": ctx.backbone}
    return _Fitted(
        make,
        gaussian=tab.gaussian,
        info=info,
        notes=tab.notes,
        model=tab.model,
        inputs=inputs,
        dims=dims,
    )


def _fit_copula(sklar: SklarJoint, y: np.ndarray) -> tuple[GaussianCopula | None, int]:
    """GaussianCopula on the normal scores of the complete rows of ``y`` (None if too few)."""
    keep = np.isfinite(y).all(axis=1)
    if int(keep.sum()) < MIN_ROWS:
        return None, int(keep.sum())
    z = sklar.normal_scores(_t(np.nan_to_num(y), sklar.device))
    return GaussianCopula().fit(z[torch.as_tensor(keep, device=z.device)]), int(keep.sum())


def _embed_quantile(ctx: _Ctx2, method: str) -> _Fitted:
    if "embed_q" not in ctx.cache:
        b, dev = ctx.budget, ctx.dev
        t0 = perf_counter()
        y = ctx.data.y["train"]
        engine = QuantileNetworkEngine(
            hidden=b.hidden,
            max_epochs=b.max_epochs,
            patience=b.patience,
            batch_size=b.batch_size,
            lr=b.lr,
            weight_decay=b.weight_decay,
            seed=ctx.seed,
        ).fit(
            _t(ctx.feats["train"], dev),
            _t(np.nan_to_num(y), dev),
            torch.as_tensor(np.isfinite(y)).to(dev),
        )
        with torch.no_grad():
            marg = engine.predict(_t(ctx.feats["recal"], dev))
            copula, n_rec = _fit_copula(as_joint(marg), ctx.data.y["recal"])
        ctx.cache["embed_q"] = (engine, copula, n_rec, perf_counter() - t0)
    engine, copula, n_rec, train_s = ctx.cache["embed_q"]
    independent = method == "embed_QuantileIndependent"
    if not independent and copula is None:
        raise RuntimeError(f"only {n_rec} complete recalibration rows for the copula")
    feats, dev = ctx.feats, ctx.dev

    def make(part: str, rows: np.ndarray | None) -> JointPredictive:
        with torch.no_grad():
            marg = engine.predict(_t(_rows(feats[part], rows), dev))
            if not isinstance(marg, QuantileMarginals):
                raise TypeError(f"QuantileNetworkEngine returned {type(marg).__name__}")
            return as_joint(marg, dependence=None if independent else copula)

    info = {
        "_train_s": train_s,
        "NRecalComplete": n_rec,
        "EmbedSeconds": round(ctx.embed_s, 2),
        "Backbone": ctx.backbone,
    }
    return _Fitted(make, info=info, notes=_NOTES[method])


# ---------------------------------------------------------------- Route B
@dataclass(frozen=True)
class CnnBudget:
    max_epochs: int
    patience: int
    batch_size: int
    lr: float = 1e-3
    weight_decay: float = 1e-4


def cnn_budget(cfg: HarnessConfig) -> CnnBudget:
    if cfg.smoke:
        return CnnBudget(max_epochs=min(max(int(cfg.epochs), 1), 2), patience=1, batch_size=32)
    return CnnBudget(max_epochs=max(1, int(cfg.epochs)), patience=8, batch_size=128)


def _encoder(in_channels: int) -> nn.Module:
    from torchvision.models import resnet18

    net = resnet18(weights=None, num_classes=CNN_WIDTH)
    if in_channels != 3:
        net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    return net


class _Normaliser:
    """Per-channel standardisation of a split's images (training statistics)."""

    def __init__(self, train: np.ndarray) -> None:
        x = _as_float(train[: min(len(train), 1024)])
        self.mean = x.mean(dim=(0, 2, 3), keepdim=True)
        self.std = x.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)

    def __call__(self, batch: np.ndarray, dev: torch.device) -> Tensor:
        return ((_as_float(batch) - self.mean) / self.std).to(dev)


def _dihedral(x: Tensor, gen: torch.Generator) -> Tensor:
    k = int(torch.randint(4, (1,), generator=gen))
    x = torch.rot90(x, k, dims=(2, 3)) if k else x
    return x.flip(-1) if bool(torch.rand(1, generator=gen) < 0.5) else x


class _CnnRow:
    """An encoder plus head trained end to end; the loss sees (context, y, mask)."""

    def __init__(
        self,
        ctx: _Ctx2,
        head: nn.Module,
        loss: Callable[[Tensor, Tensor, Tensor], Tensor],
        complete_only: bool = False,
    ) -> None:
        self.ctx = ctx
        self.head = head
        self.loss = loss
        self.complete_only = complete_only
        self.norm = _Normaliser(ctx.data.images["train"])
        torch.manual_seed(ctx.seed)
        self.encoder = _encoder(int(ctx.data.images["train"].shape[1]))
        self.model = nn.ModuleList([self.encoder, self.head]).to(ctx.dev)
        self.contexts: dict[str, Tensor] = {}

    def _batch_loss(self, imgs: np.ndarray, y: np.ndarray, aug: torch.Generator | None) -> Tensor:
        dev = self.ctx.dev
        x = self.norm(imgs, dev)
        if aug is not None:
            x = _dihedral(x, aug)
        mask = torch.as_tensor(np.isfinite(y)).to(dev)
        return self.loss(self.encoder(x), _t(np.nan_to_num(y), dev), mask)

    def fit(self) -> dict[str, Any]:
        ctx, b = self.ctx, cnn_budget(self.ctx.cfg)
        imgs, y = ctx.data.images["train"], ctx.data.y["train"]
        rows = np.arange(len(y))
        if self.complete_only:
            rows = rows[np.isfinite(y).all(axis=1)]
        gen = torch.Generator().manual_seed(ctx.seed)
        groups = ctx.data.train_groups
        if groups is None:
            perm = rows[torch.randperm(len(rows), generator=gen).numpy()]
            n_val = max(8, int(round(VAL_FRACTION * len(perm))))
            val, train = np.sort(perm[:n_val]), perm[n_val:]
        else:
            # Early stopping on whole simulations: maps of one simulation share their
            # targets, so a row-wise split would validate on near-copies of training rows.
            uniq = np.unique(groups[rows])
            uniq = uniq[torch.randperm(len(uniq), generator=gen).numpy()]
            held = np.isin(groups[rows], uniq[: max(1, int(round(VAL_FRACTION * len(uniq))))])
            val, train = np.sort(rows[held]), rows[~held]
        opt = torch.optim.AdamW(self.model.parameters(), lr=b.lr, weight_decay=b.weight_decay)
        best, best_state, wait, epochs = math.inf, copy.deepcopy(self.model.state_dict()), 0, 0
        for epoch in range(b.max_epochs):
            self.model.train()
            order = train[torch.randperm(len(train), generator=gen).numpy()]
            for start in range(0, len(order), b.batch_size):
                idx = np.sort(order[start : start + b.batch_size])
                if len(idx) < 2:
                    continue
                loss = self._batch_loss(imgs[idx], y[idx], gen)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
                opt.step()
            self.model.eval()
            with torch.no_grad():
                total = 0.0
                for start in range(0, len(val), 512):
                    idx = val[start : start + 512]
                    total += float(self._batch_loss(imgs[idx], y[idx], None)) * len(idx)
                current = total / len(val)
            epochs = epoch + 1
            if current < best - 1e-6:
                best, best_state, wait = current, copy.deepcopy(self.model.state_dict()), 0
            else:
                wait += 1
                if wait >= b.patience:
                    break
        self.model.load_state_dict(best_state)
        self.model.eval()
        return {
            "Epochs": epochs,
            "BestValLoss": round(best, 4),
            "NTrainRows": len(rows),
            "ValSplit": "row" if groups is None else "simulation",
        }

    def context(self, part: str, rows: np.ndarray | None) -> Tensor:
        if part not in self.contexts:
            imgs = self.ctx.data.images[part]
            with torch.no_grad():
                out = [
                    self.encoder(self.norm(imgs[s : s + 512], self.ctx.dev))
                    for s in range(0, len(imgs), 512)
                ]
            self.contexts[part] = torch.cat(out)
        ctx = self.contexts[part]
        return ctx if rows is None else ctx[torch.as_tensor(rows, device=ctx.device)]


class _CholeskyHead(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.d = d
        self.lin = nn.Linear(CNN_WIDTH, d + d * (d + 1) // 2)
        rows, cols = torch.tril_indices(d, d, offset=-1)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("cols", cols, persistent=False)

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor]:
        out, d = self.lin(h), self.d
        diag = F.softplus(out[:, d : 2 * d] + 0.5413) + 1e-3
        tril = torch.diag_embed(diag)
        tril[:, self.rows, self.cols] = out[:, 2 * d :]
        return out[:, :d], tril


class _QuantileHead(nn.Module):
    """Monotone quantiles ``[n, Q, d]``: a first knot plus positive increments."""

    def __init__(self, d: int, n_levels: int) -> None:
        super().__init__()
        self.d, self.q = d, n_levels
        self.lin = nn.Linear(CNN_WIDTH, n_levels * d)

    def forward(self, h: Tensor) -> Tensor:
        raw = self.lin(h).reshape(-1, self.q, self.d)
        steps = F.softplus(raw[:, 1:]) + 1e-4
        return torch.cat([raw[:, :1], raw[:, :1] + steps.cumsum(dim=1)], dim=1)


def _cnn_gaussian(ctx: _Ctx2) -> _Fitted:
    d = ctx.data.d
    head = _CholeskyHead(d)

    # Float64 densities: the masked density re-factorises L L^T, which fails in float32
    # once the predicted correlations approach +-1 (seen on camels_mtot).
    def loss(h: Tensor, y: Tensor, mask: Tensor) -> Tensor:
        mean, tril = head(h)
        return -GaussianJoint(mean.double(), tril.double()).log_prob(y.double(), mask).mean()

    row = _CnnRow(ctx, head, loss)
    info = row.fit()
    mvn = MultivariateGaussianLoss(n_features=d)

    def make(part: str, rows: np.ndarray | None) -> JointPredictive:
        with torch.no_grad():
            mean, tril = (t.double() for t in head(row.context(part, rows)))
        pred = as_joint(mvn, (mean, tril @ tril.mT))
        if not isinstance(pred, GaussianJoint):
            raise TypeError(f"as_joint(MultivariateGaussianLoss) gave {type(pred).__name__}")
        return pred

    return _Fitted(make, gaussian=True, info=info, notes=_NOTES["cnn_Gaussian"])


def _cnn_flow(ctx: _Ctx2) -> _Fitted:
    y = ctx.data.y["train"]
    complete = y[np.isfinite(y).all(axis=1)]
    if len(complete) < MIN_ROWS:
        raise RuntimeError(f"only {len(complete)} complete training rows for the flow")
    flow = create_flow_model(
        n_features=ctx.data.d,
        context_dim=CNN_WIDTH,
        flow_type="nsf",
        n_transforms=FLOW_TRANSFORMS,
        hidden_features=[64, 64],
        bound=recommended_tail_bound(torch.as_tensor(complete)),
    )
    head = NormalizingFlowLoss(flow=flow)

    def loss(h: Tensor, yb: Tensor, mask: Tensor) -> Tensor:
        del mask  # complete rows only
        return -head.log_prob(h, yb).mean()

    row = _CnnRow(ctx, head, loss, complete_only=True)
    info = row.fit()

    def make(part: str, rows: np.ndarray | None) -> JointPredictive:
        pred = as_joint(head, row.context(part, rows))
        if not isinstance(pred, FlowJoint):
            raise TypeError(f"as_joint(NormalizingFlowLoss) gave {type(pred).__name__}")
        return pred

    return _Fitted(make, info=info, notes=_NOTES["cnn_Flow"])


def _cnn_quantile(ctx: _Ctx2, method: str) -> _Fitted:
    if "cnn_q" not in ctx.cache:
        t0 = perf_counter()
        head = _QuantileHead(ctx.data.d, len(QUANTILE_LEVELS))
        qloss = MultiQuantileLoss(quantiles=list(QUANTILE_LEVELS)).to(ctx.dev)

        def loss(h: Tensor, y: Tensor, mask: Tensor) -> Tensor:
            return qloss(head(h), y, mask=mask)

        row = _CnnRow(ctx, head, loss)
        info = row.fit()
        with torch.no_grad():
            indep = as_joint(qloss, head(row.context("recal", None)))
        if not isinstance(indep, SklarJoint):
            raise TypeError(f"as_joint(MultiQuantileLoss) gave {type(indep).__name__}")
        copula, n_rec = _fit_copula(indep, ctx.data.y["recal"])
        ctx.cache["cnn_q"] = (row, head, qloss, copula, n_rec, info, perf_counter() - t0)
    row, head, qloss, copula, n_rec, info, train_s = ctx.cache["cnn_q"]
    independent = method == "cnn_QuantileIndependent"
    if not independent and copula is None:
        raise RuntimeError(f"only {n_rec} complete recalibration rows for the copula")

    def make(part: str, rows: np.ndarray | None) -> JointPredictive:
        with torch.no_grad():
            q = head(row.context(part, rows))
        return as_joint(qloss, q, dependence=None if independent else copula)

    out = {**info, "_train_s": train_s, "NRecalComplete": n_rec}
    return _Fitted(make, info=out, notes=_NOTES[method])


def _cnn_copula_spline(ctx: _Ctx2) -> _Fitted:
    head = GaussianCopulaSplineHead(CNN_WIDTH, ctx.data.d, width=COPULA_WIDTH, bins=COPULA_BINS)

    def loss(h: Tensor, y: Tensor, mask: Tensor) -> Tensor:
        return -head.intrinsic_log_prob(h, y, mask).mean()

    row = _CnnRow(ctx, head, loss)
    info = row.fit()

    def make(part: str, rows: np.ndarray | None) -> JointPredictive:
        pred = as_joint(head, row.context(part, rows))
        if not isinstance(pred, CopulaSplineJoint):
            raise TypeError(f"as_joint(GaussianCopulaSplineHead) gave {type(pred).__name__}")
        return pred

    return _Fitted(make, info=info, notes=_NOTES["cnn_CopulaSpline"])


# --------------------------------------------------------------- baseline
def em_gaussian(
    y: np.ndarray, max_iter: int = 200, tol: float = 1e-8
) -> tuple[np.ndarray, np.ndarray, int]:
    """Maximum-likelihood mean and covariance of rows with missing entries (EM).

    ``y`` ``[n, d]`` with ``NaN`` for missing entries (assumed missing at random).
    Each E-step replaces the missing entries of a row by their conditional mean
    given its observed entries and adds their conditional covariance; returns
    ``(mean, covariance, iterations)``. Complete data converge in one step.
    """
    y = np.asarray(y, dtype=np.float64)
    n, d = y.shape
    obs = np.isfinite(y)
    mean = np.nanmean(y, axis=0)
    cov = np.diag(np.nanvar(y, axis=0) + 1e-9)
    patterns, inverse = np.unique(obs, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    it = 0
    for it in range(1, max_iter + 1):
        filled = np.where(obs, y, 0.0)
        extra = np.zeros((d, d))
        for k, pat in enumerate(patterns):
            rows = np.flatnonzero(inverse == k)
            miss = ~pat
            if not miss.any():
                continue
            if pat.any():
                gain = np.linalg.solve(cov[np.ix_(pat, pat)], cov[np.ix_(pat, miss)]).T
                resid = y[np.ix_(rows, np.flatnonzero(pat))] - mean[pat]
                filled[np.ix_(rows, np.flatnonzero(miss))] = mean[miss] + resid @ gain.T
                cond = cov[np.ix_(miss, miss)] - gain @ cov[np.ix_(pat, miss)]
            else:
                filled[np.ix_(rows, np.flatnonzero(miss))] = mean[miss]
                cond = cov[np.ix_(miss, miss)]
            extra[np.ix_(miss, miss)] += len(rows) * cond
        new_mean = filled.mean(axis=0)
        centred = filled - new_mean
        new_cov = (centred.T @ centred + extra) / n
        delta = max(float(np.abs(new_mean - mean).max()), float(np.abs(new_cov - cov).max()))
        mean, cov = new_mean, new_cov
        if delta < tol:
            break
    return mean, cov, it


def _unconditional(ctx: _Ctx2) -> _Fitted:
    mean, cov, iters = em_gaussian(ctx.data.y["train"])
    chol = _t(np.linalg.cholesky(cov), ctx.dev)
    loc = _t(mean, ctx.dev)
    data = ctx.data

    def make(part: str, rows: np.ndarray | None) -> JointPredictive:
        n = len(data.y[part]) if rows is None else len(rows)
        return GaussianJoint(loc.expand(n, -1), chol)

    return _Fitted(make, gaussian=True, info={"EMIterations": iters}, notes=_NOTES[_BASELINE])


# -------------------------------------------------------------- evaluation
def _crps_obs(draws: Tensor, y: Tensor, mask: Tensor) -> float:
    """Mean CRPS of the observed entries from ``draws`` ``[n, S, d]`` (energy form)."""
    d1 = (draws - y.unsqueeze(1)).abs().mean(dim=1)
    half = draws.shape[1] // 2
    d2 = (draws[:, :half] - draws[:, half : 2 * half]).abs().mean(dim=1)
    crps = d1 - 0.5 * d2
    return float(crps[mask].mean())


def _cluster_se(covered: Tensor, groups: np.ndarray | None) -> float | None:
    """Cluster-robust standard error of a coverage (test rows clustered by ``groups``).

    On ``camels_mtot`` the 15 maps of a simulation share their targets, so the
    binomial standard error of a coverage over maps is too small; this is the
    sandwich estimate over simulations, k / (k - 1) * sum_g (sum_{i in g} e_i)^2 / n^2.
    """
    if groups is None:
        return None
    c = covered.double().cpu().numpy().reshape(-1)
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    k = int(inv.max()) + 1
    if k < 2:
        return None
    resid = np.bincount(inv, weights=c - c.mean(), minlength=k)
    return float(math.sqrt(k / (k - 1) * float((resid**2).sum())) / len(c))


def _complete_block(ctx: _Ctx2, f: _Fitted, rows_te: np.ndarray, rows_cal: np.ndarray) -> dict:
    """The tabular suite's metrics on the complete test rows."""
    b, dev, data = ctx.budget, ctx.dev, ctx.data
    out: dict[str, Any] = {}
    y = _t(data.y["test"][rows_te], dev)
    pred = f.make("test", rows_te)
    lp_np = np.full(len(rows_te), np.nan)
    if pred.has_density:
        lp = pred.log_prob(y)
        out.update(_nll_block(lp, None))
        lp_np = lp.double().cpu().numpy()
    draws = pred.sample(ctx.n_draws)
    scores = draw_scores(y.double().cpu().numpy(), draws.double().cpu().numpy(), lp_np, None)
    out.update(
        {
            "ES": scores["ES"],
            "VS": scores["VS"],
            "CRPS": scores["CRPS"],
            "PIT_KS": scores["PIT_KS"],
            "DrawFailureRate": scores["FailureRate"],
            "NDraws": ctx.n_draws,
            "DependenceErr": float(dependence_error(draws, y).frobenius),
        }
    )
    pre = prerank_histograms(draws, y, seed=ctx.seed)
    idx = int(pre.p_values_holm.argmin())
    out["PreRankMinHolmP"] = float(pre.p_values_holm[idx])
    out["PreRankMin"] = pre.names[idx]
    if pred.has_density:
        hpd = hpd_calibration(pred.hpd_level(y, n_samples=b.hpd_samples))
        out["HPD_KS"] = float(hpd.ks_statistic)
        out["HPD_KS_p"] = float(hpd.p_value)
    if pred.has_latent:
        out["LatentCalErr"] = float(latent_calibration_error(pred, y))
    if f.gaussian:
        try:
            nees = nees_consistency(pred.mean().double(), pred.covariance().double(), y.double())
        except ValueError as exc:  # recorded, not hidden
            out["NEES"], out["NEESVerdict"] = None, f"failed: {type(exc).__name__}: {exc}"
        else:
            out["NEES"], out["NEESVerdict"] = float(nees.statistic), nees.verdict
    pred_cal = f.make("cal", rows_cal)
    y_cal = _t(data.y["cal"][rows_cal], dev)
    default = default_score(pred, False)
    covered_default: Tensor | None = None
    groups = None if data.test_groups is None else data.test_groups[rows_te]
    if groups is not None:
        out["NTestGroups"] = len(np.unique(groups))
    for name, score in _score_set(pred, b).items():
        region = JointConformal(score, ALPHA).calibrate(pred_cal, y_cal).region(pred)
        covered = region.contains(y)
        out[f"Coverage90_{name}"] = float(covered.double().mean())
        if groups is not None:
            out[f"Coverage90ClusterSE_{name}"] = _cluster_se(covered, groups)
        lv, lv_se, inf_frac = _volume(region, b.volume_samples)
        out[f"LogVolume90_{name}"], out[f"LogVolume90SE_{name}"] = lv, lv_se
        if inf_frac > 0:
            out[f"LogVolume90InfFrac_{name}"] = inf_frac
        if name == default:
            covered_default = covered.cpu()
    assert covered_default is not None
    out["DefaultScore"] = default
    feats = torch.as_tensor(ctx.wsc["test"][rows_te], dtype=torch.float64)
    slab = worst_slab_coverage(
        feats, covered_default, n_directions=b.slab_directions, seed=ctx.seed
    )
    out["WorstSlabCoverage90"] = float(slab.coverage)
    out["WorstSlabCoverage90SE"] = float(slab.standard_error)
    gap = conditional_coverage_gap(feats, covered_default, ALPHA, seed=ctx.seed)
    out["CondCoverageGap"] = float(gap.brier)
    out["CondCoverageGapSE"] = float(gap.brier_se)
    out["CondCoverageGapP"] = float(gap.p_value)
    if f.model is not None and f.inputs is not None:
        reg = f.model.region(f.inputs("test", rows_te))
        out["RegionScore"] = type(reg.score).__name__
        out["RegionCoverage90"] = float(reg.contains(y).double().mean())
        out["RegionLogVolume90"] = _volume(reg, b.volume_samples)[0]
    return out


def _masked_block(ctx: _Ctx2, f: _Fitted) -> dict[str, Any]:
    """Every test row with its observed entries (targets missing by design)."""
    b, dev, data = ctx.budget, ctx.dev, ctx.data
    out: dict[str, Any] = {}
    y = _t(np.nan_to_num(data.y["test"]), dev)
    m = torch.as_tensor(data.mask("test")).to(dev)
    pred = f.make("test", None)
    if pred.has_density and pred.exact_marginals:
        lp = pred.log_prob(y, m)
        out.update(_nll_block(lp, None, "Masked"))
        finite = torch.isfinite(lp)
        out["NLLMaskedPerTarget"] = float(-lp[finite].sum() / m[finite].sum())
    draws = pred.sample(ctx.n_draws)
    out["CRPSObs"] = _crps_obs(draws.double(), y.double(), m)
    always = m.all(dim=0)
    if int(always.sum()) >= 2:
        keep = always.cpu().numpy()
        s = draw_scores(
            y[:, always].double().cpu().numpy(),
            draws[:, :, always].double().cpu().numpy(),
            np.full(len(y), np.nan),
            None,
        )
        out["ES_always"] = s["ES"]
        out["AlwaysObserved"] = [n for n, k in zip(data.names, keep, strict=True) if k]
    y_cal = _t(np.nan_to_num(data.y["cal"]), dev)
    m_cal = torch.as_tensor(data.mask("cal")).to(dev)
    pred_cal = f.make("cal", None)
    for name, score in _score_set(pred, b).items():
        if not score.supports_mask or (name == "Density" and not pred.exact_marginals):
            continue
        conf = JointConformal(score, ALPHA).calibrate(pred_cal, y_cal, mask=m_cal)
        region = conf.region(pred)
        covered = region.contains(y, mask=m)
        out[f"Coverage90Masked_{name}"] = float(covered.double().mean())
        # A score that saturates (the masked Mahalanobis score is a chi-square CDF, which
        # rounds to 1 for large distances) can tie at the threshold: a threshold at the
        # score's maximum makes the region the whole space.
        thr = conf.thresholds_.reshape(-1)[0]
        cal_scores = score.score(pred_cal, y_cal, mask=m_cal)
        out[f"ThresholdMasked_{name}"] = float(thr)
        out[f"TiedAtThresholdMasked_{name}"] = float((cal_scores >= thr).double().mean())
        out[f"LogVolume90Masked_{name}"] = _volume(region, b.volume_samples)[0]
        if name == "Mahalanobis":
            by_mask = coverage_by_mask(covered.cpu(), m.cpu())
            big = by_mask.counts >= 20
            cov = by_mask.coverage[big]
            out["CoverageByMaskMin"] = float(cov.min()) if cov.numel() else None
            out["CoverageByMaskMax"] = float(cov.max()) if cov.numel() else None
            out["NMaskPatterns"] = int(by_mask.counts.numel())
            out["CoverageByMaskTable"] = "; ".join(
                f"{''.join('1' if v else '0' for v in pat.tolist())}:{float(c):.3f}(n={int(k)})"
                for pat, c, k in zip(
                    by_mask.patterns, by_mask.coverage, by_mask.counts, strict=True
                )
            )
    if f.model is not None and f.inputs is not None:
        reg = f.model.region(f.inputs("test", None))
        out["RegionCoverage90Masked"] = float(reg.contains(y, mask=m).double().mean())
    return out


def _interest_block(ctx: _Ctx2, f: _Fitted) -> dict[str, Any]:
    """Targets of interest with the nuisance targets marginalised (no oracle on real data)."""
    b, dev, data = ctx.budget, ctx.dev, ctx.data
    dims = list(data.interest)
    k = len(dims)
    seen_te = np.flatnonzero(data.mask("test")[:, dims].all(axis=1))
    seen_cal = np.flatnonzero(data.mask("cal")[:, dims].all(axis=1))
    y_i = _t(data.y["test"][seen_te][:, dims], dev)
    y_cal_i = _t(data.y["cal"][seen_cal][:, dims], dev)
    out: dict[str, Any] = {"InterestTargets": [data.names[j] for j in dims]}
    sub = f.dims is not None
    pred = f.make("test", seen_te)
    pred_cal = f.make("cal", seen_cal)
    marg = pred if sub else pred.marginal(dims)
    cal_marg = pred_cal if sub else pred_cal.marginal(dims)
    out["InterestMarginalHasDensity"] = bool(marg.has_density)
    if marg.has_density:
        out.update(_nll_block(marg.log_prob(y_i), None, "_interest"))
    if not sub and pred.exact_marginals:
        mask = torch.zeros(len(seen_te), data.d, dtype=torch.bool, device=dev)
        mask[:, dims] = True
        y_all = _t(np.nan_to_num(data.y["test"][seen_te]), dev)
        out.update(_nll_block(pred.log_prob(y_all, mask), None, "_interest_masked"))
    name = default_score(marg, False)
    score = _score_set(marg, b)[name]
    region = JointConformal(score, ALPHA).calibrate(cal_marg, y_cal_i).region(marg)
    out["InterestScore"] = name
    covered_i = region.contains(y_i)
    out["Coverage90_interest"] = float(covered_i.double().mean())
    if data.test_groups is not None:
        out["Coverage90ClusterSE_interest"] = _cluster_se(covered_i, data.test_groups[seen_te])
    out["LogVolume90_interest"], out["LogVolume90SE_interest"], _ = _volume(
        region, b.volume_samples
    )
    direct = JointConformal(MahalanobisScore(), ALPHA).calibrate(cal_marg, y_cal_i).region(marg)
    out["Coverage90_interest_Mahalanobis"] = float(direct.contains(y_i).double().mean())
    out["LogVolume90_interest_Mahalanobis"] = _volume(direct, b.volume_samples)[0]
    full_te = np.flatnonzero(data.mask("test").all(axis=1))
    full_cal = np.flatnonzero(data.mask("cal").all(axis=1))
    if not sub and len(full_te) >= MIN_ROWS and len(full_cal) >= MIN_ROWS:
        # Projection of the joint Mahalanobis region onto the targets of interest.
        y_full = _t(data.y["test"][full_te], dev)
        joint = JointConformal(MahalanobisScore(), ALPHA).calibrate(
            f.make("cal", full_cal), _t(data.y["cal"][full_cal], dev)
        )
        radius = joint.thresholds_.reshape(-1)[0].double().cpu()
        p_full = f.make("test", full_te)
        mean, cov = p_full.mean().double().cpu(), p_full.covariance().double().cpu()
        m_i, c_ii = mean[:, dims], cov[:, dims][:, :, dims]
        chol = torch.linalg.cholesky(c_ii)
        resid = (y_full[:, dims].double().cpu() - m_i).unsqueeze(-1)
        dist = torch.linalg.solve_triangular(chol, resid, upper=False).squeeze(-1).norm(dim=-1)
        log_ball = 0.5 * k * math.log(math.pi) - math.lgamma(0.5 * k + 1.0)
        half_log_det = chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        out["ProjCoverage90_interest"] = float((dist <= radius).double().mean())
        out["ProjLogVolume90_interest"] = float((log_ball + k * radius.log() + half_log_det).mean())
        if f.gaussian:
            nuis = [j for j in range(data.d) if j not in dims]
            g = GaussianJoint.from_covariance(mean, cov)
            lp = g.condition(nuis, y_full[:, nuis].double().cpu()).log_prob(
                y_full[:, dims].double().cpu()
            )
            out.update(_nll_block(lp, None, "Cond_interest"))
    if f.model is not None and f.inputs is not None:
        reg = f.model.region(f.inputs("test", seen_te), interest=None if sub else dims)
        out["RegionCoverage90_interest"] = float(reg.contains(y_i).double().mean())
        out["RegionLogVolume90_interest"] = _volume(reg, b.volume_samples)[0]
    return out


def evaluate_row(ctx: _Ctx2, f: _Fitted) -> dict[str, Any]:
    """All metrics of one fitted row on the test split."""
    data = ctx.data
    out: dict[str, Any] = {}
    with torch.no_grad():
        probe = f.make("test", np.arange(min(2, len(data.y["test"]))))
        out.update(
            HasDensity=bool(probe.has_density),
            HasLatent=bool(probe.has_latent),
            ExactMarginals=bool(probe.exact_marginals),
        )
        if f.dims is None:
            rows_te = np.flatnonzero(data.mask("test").all(axis=1))
            rows_cal = np.flatnonzero(data.mask("cal").all(axis=1))
            out["NTestComplete"], out["NCalComplete"] = len(rows_te), len(rows_cal)
            if len(rows_te) >= MIN_ROWS and len(rows_cal) >= MIN_ROWS:
                out.update(_complete_block(ctx, f, rows_te, rows_cal))
            if data.missing:
                out.update(_masked_block(ctx, f))
        if data.interest:
            out.update(_interest_block(ctx, f))
    return out


# -------------------------------------------------------------------- suite
def methods_for(dataset: str, interest: bool | None = None) -> list[str]:
    if interest is None:
        interest = dataset in ("camels_mtot", "galaxiesml_joint", TOY)
    methods = [m for m in _ALL if interest or m != _INTEREST_ROW]
    wanted = {m.strip() for m in os.environ.get(METHODS_ENV, "").split(",") if m.strip()}
    if not wanted:
        return methods
    if "embed" in wanted:
        wanted |= {m for m in methods if m.startswith("embed_")} | {_BASELINE}
    if "cnn" in wanted:
        wanted |= {m for m in methods if m.startswith("cnn_")} | {_BASELINE}
    return [m for m in methods if m in wanted]


def _route(method: str) -> str:
    if method.startswith("embed_"):
        return "A"
    return "B" if method.startswith("cnn_") else ""


def _fit(ctx: _Ctx2, method: str) -> _Fitted:
    if method in _EMBED_TR:
        return _embed_regressor(ctx, method.removeprefix("embed_JointRegressor_"))
    if method == _INTEREST_ROW:
        return _embed_regressor(ctx, "auto", dims=list(ctx.data.interest))
    if method in _EMBED_Q:
        return _embed_quantile(ctx, method)
    if method == "cnn_Gaussian":
        return _cnn_gaussian(ctx)
    if method == "cnn_Flow":
        return _cnn_flow(ctx)
    if method in ("cnn_Quantile", "cnn_QuantileIndependent"):
        return _cnn_quantile(ctx, method)
    if method == "cnn_CopulaSpline":
        return _cnn_copula_spline(ctx)
    if method == _BASELINE:
        return _unconditional(ctx)
    raise ValueError(f"unknown image_joint method {method!r}")


class ImageJointSuite(HarnessRunner):
    """``torchregress.joint`` on real images: frozen embeddings and end-to-end CNN heads."""

    @property
    def name(self) -> str:
        return "image_joint"

    @property
    def description(self) -> str:
        return (
            "Joint multi-target regression on real images (CAMELS maps, Galaxy Zoo DECaLS "
            "votes, GalaxiesML cutouts) through torchregress.joint: JointRegressor and its "
            "heads on frozen DINOv2 embeddings, and ResNet18 heads trained end to end "
            "(Gaussian, flow, quantile, copula spline) through as_joint, with conformal "
            "regions, independent-target and unconditional baselines"
        )

    @property
    def supported_datasets(self) -> list[str]:
        return [*REAL_DATASETS, TOY]

    def methods(self) -> list[str]:
        return list(_ALL)

    def library_name(self, method: str) -> str:
        return "reference" if method == _BASELINE else "torchregress"

    def library_version(self, method: str) -> str:
        return "" if method == _BASELINE else _version("torchregress")

    def method_notes(self, method: str) -> str:
        if method in _NOTES:
            return _NOTES[method]
        if method in _EMBED_TR:
            kind = method.removeprefix("embed_JointRegressor_")
            return f"JointRegressor(method={kind!r}) on frozen DINOv2 embeddings"
        return ""

    def _row(self, ctx: _Ctx2, method: str) -> dict[str, Any]:
        if not ctx.feats:
            # Route A's features, and the slab features of every row's coverage diagnostics.
            embed(ctx)
        t0 = perf_counter()
        fitted = _fit(ctx, method)
        train_s = float(fitted.info.pop("_train_s", perf_counter() - t0))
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
        """Load the dataset and return one row per method."""
        del scenario_name
        cfg = config or HarnessConfig()
        failed = {"NLL": None, "ES": None, "train_s": None, "eval_s": None}
        try:
            if dataset_name not in self.supported_datasets:
                raise ValueError(f"unknown dataset {dataset_name!r}")
            data = load_data(dataset_name, cfg, None if dataset_name == TOY else splits)
            splits = None  # the suite holds its own copy from here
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
        ctx = _Ctx2(dataset_name, data, cfg, budget_for(cfg), _device())
        rows: list[dict[str, Any]] = []
        for method in methods_for(dataset_name, bool(data.interest)):
            set_harness_seed(cfg.seed)
            base = {
                "Method": f"{self.name}/{method}",
                "Library": self.library_name(method),
                "LibraryVersion": self.library_version(method),
                "Dataset": dataset_name,
                "Suite": self.name,
                "SourceURL": data.source,
                "SyntheticFallback": False,
                "SyntheticData": data.synthetic,
                "Device": str(ctx.dev),
                "Route": _route(method),
                "NTrain": len(data.y["train"]),
                "NRecal": len(data.y["recal"]),
                "NCal": len(data.y["cal"]),
                "NTest": len(data.y["test"]),
                "NTargets": data.d,
                "TargetNames": list(data.names),
                "ObservedFraction": float(np.mean(data.mask("train"))),
            }
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    metrics = self._row(ctx, method)
                note = metrics.pop("_notes", None) or self.method_notes(method)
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
        raise NotImplementedError("image_joint uses custom run()")

    def predict(
        self, method: str, model_state: Any, X_test: np.ndarray, config: HarnessConfig
    ) -> dict[str, np.ndarray]:
        raise NotImplementedError("image_joint uses custom run()")

    def evaluate(
        self,
        method: str,
        predictions: dict[str, np.ndarray],
        y_test: np.ndarray,
        config: HarnessConfig,
    ) -> dict[str, float]:
        raise NotImplementedError("image_joint uses custom run()")

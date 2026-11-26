"""Known-plus-learned covariance Gaussian likelihood suite.

Benchmarks ``torchregress.losses.KnownCovarianceGaussianNLL`` and
``known_covariance_gaussian_nll`` (per-row result container
``KnownCovarianceGaussianResult``) on multi-target regressions whose targets
come with a per-row *known* measurement covariance while the model has an
*intrinsic* covariance it must learn::

    y_i = f(x_i) + e_i,    e_i ~ N(0, K_i + M_i),
    M_i = diag(s_i^2) + U U^T,

with ``K_i`` given and ``f``, ``s``, ``U`` unknown.  15% of the target entries
are missing completely at random; a missing entry is ``NaN`` in the target and
in the known covariance and is marginalised exactly by the loss (principal
submatrix of the observed block).

Datasets are generated in-suite (synthetic by design, known mean and
covariance; the truth is inside the model class of the matched row):

* ``kc_multitarget_d4`` - 4 targets, nonlinear mean in 6 features, dense
  random correlated heteroscedastic ``K_i`` per row, constant diagonal scatter
  plus a rank-1 constant factor (``scatter="constant"``, ``rank=1``,
  ``factor="constant"``); 4000 train / 1000 validation / 2000 test rows.
* ``kc_multitarget_d16`` - the same with 16 targets and a rank-2 factor
  (scaling check).
* ``kc_fractional_scatter`` - 6 positive (flux-like) targets, diagonal known
  variances (``known_variance``), intrinsic variance ``(a f(x))^2 + b^2``
  proportional to the prediction (``scatter="fractional"``).

Rows:

* ``tr_KnownCov_*`` - one shared MLP mean network (``suites._backbones._MLP``)
  per row, trained with ``KnownCovarianceGaussianNLL`` in the configuration
  matching the design (``ConstantLowRank`` / ``Fractional``) and in
  mis-specified ones: ``ConstantDiag`` (no correlated term; on the fractional
  design, no multiplicative term), ``NoScatter`` (``scatter="none"``: the known
  covariance alone, i.e. intrinsic scatter ignored) and, on the fractional
  design, ``PredictedScale`` (the network predicts the scatter, passed as
  ``model_scale``).
* ``tr_MaskedDiagGaussian`` - the same MLP with a ``[mean, log variance]``
  head and ``GaussianNLLLoss`` with element masks: ignores the known covariance.
* ``oracle_truth`` (reference) - true mean and true total covariance scored
  with ``known_covariance_gaussian_nll``: the bound every row approaches.
* ``parity_scipy_logpdf`` (scipy) and ``parity_torch_mvn`` (torch) - no
  training: per-row NLL of ``known_covariance_gaussian_nll`` in float64 on the
  test residuals (masked rows included, plus one row with nothing observed and
  one fully observed) against ``scipy.stats.multivariate_normal.logpdf`` and
  ``torch.distributions.MultivariateNormal`` on the sub-setted mean and
  covariance.  The scipy row also checks ``chi2``, ``log_det``, ``dof`` and the
  whitened residual against a NumPy solve / slogdet.

Metrics on the held-out test set, all from the fields of
``KnownCovarianceGaussianResult``: ``NLL`` (mean per-row joint NLL of the
observed sub-vector, rows with nothing observed excluded), ``NLLGapToOracle``,
``RMSE`` (observed entries) and ``MeanRMSE`` (against the noise-free mean),
``Chi2PerDof`` (sum of ``chi2`` over sum of ``dof``; 1 = honest covariance) and
``Chi2PerDofSE`` (standard error from the squared whitened residuals),
``Coverage68`` / ``Coverage95`` (rows whose ``chi2`` lies inside the chi-square
region with ``dof`` degrees of freedom), ``MeanLogDetPerDof`` (sharpness),
``ScatterErr`` (mean relative Frobenius error of the learned intrinsic
covariance ``diag(s^2) + U U^T``), ``DiagScatterErr`` (relative error of the
diagonal scatter ``s``), ``FactorCovErr`` (relative Frobenius error of
``U U^T``), ``FractionErr`` (relative error of ``a``), ``train_s``, ``eval_s``.
Parity rows report ``MaxAbsDiff``, ``MaxRelDiff`` and ``SpeedRatio`` (reference
time / library time; above 1 the library is faster).

Caveats:

* Budget: 300 epochs of Adam with validation early stopping (patience 30) in
  full mode; ``config.epochs`` only caps the smoke budget (at most 5 epochs on
  256 rows), where nothing is expected to have converged.  The learned scatter
  parameters live on the log scale and train with 10x the network learning rate.
* A row that learns no intrinsic term has ``ScatterErr = 1`` by construction;
  the scatter errors are ``None`` for ``tr_MaskedDiagGaussian``, whose variance
  is the total one (known and intrinsic are not separated).
* Trained rows are evaluated in float64 on the CPU whatever the training device.
* ``parity_torch_mvn``: ``MultivariateNormal`` has no mask support, so masked
  rows are grouped by mask pattern (one call per pattern, ``SpeedRatioMasked``);
  ``SpeedRatio`` is the fully observed batch, covariance assembly included on
  the reference side and argument validation left at its default on both.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import torch
from scipy import stats
from torch import Tensor, nn
from torchregress.losses import (
    GaussianNLLLoss,
    KnownCovarianceGaussianNLL,
    KnownCovarianceGaussianResult,
    known_covariance_gaussian_nll,
)

from harness.core import set_harness_seed
from harness.devices import current_device
from harness.runners import HarnessConfig, HarnessRunner
from suites._backbones import _MLP

N_FEATURES = 6
MISSING_FRACTION = 0.15
HIDDEN = 64
EPOCHS_FULL = 300
EPOCHS_SMOKE = 5
PATIENCE = 30
LOSS_LR_FACTOR = 10.0
INIT_FLOOR = 0.1
INIT_FRACTION = 0.03
_TRUTH_FEATURES = 8
_SIZES_FULL = (4000, 1000, 2000)  # train, validation, test
_SIZES_SMOKE = (256, 64, 256)
_PARITY_ROWS_FULL = 2000
_PARITY_ROWS_SMOKE = 256
_SOURCE = "synthetic known-covariance design in suites/tabular/known_covariance.py"
_F64 = torch.float64


@dataclass(frozen=True)
class KCDesign:
    """A known-plus-intrinsic covariance data-generating process."""

    name: str
    d: int
    scatter: str  # "constant" or "fractional" intrinsic diagonal scatter
    rank: int  # rank of the constant intrinsic factor (0 = none)
    dense_known: bool  # dense per-row known covariance, or per-row known variances
    truth_seed: int


DESIGNS: dict[str, KCDesign] = {
    "kc_multitarget_d4": KCDesign("kc_multitarget_d4", 4, "constant", 1, True, 11),
    "kc_multitarget_d16": KCDesign("kc_multitarget_d16", 16, "constant", 2, True, 12),
    "kc_fractional_scatter": KCDesign("kc_fractional_scatter", 6, "fractional", 0, False, 13),
}

_PARITY = ["parity_scipy_logpdf", "parity_torch_mvn"]
_METHODS_BY_DATASET: dict[str, list[str]] = {
    "kc_multitarget_d4": [
        "oracle_truth",
        "tr_KnownCov_ConstantLowRank",
        "tr_KnownCov_ConstantDiag",
        "tr_KnownCov_NoScatter",
        "tr_MaskedDiagGaussian",
        *_PARITY,
    ],
    "kc_multitarget_d16": [
        "oracle_truth",
        "tr_KnownCov_ConstantLowRank",
        "tr_KnownCov_ConstantDiag",
        "tr_KnownCov_NoScatter",
        "tr_MaskedDiagGaussian",
        *_PARITY,
    ],
    "kc_fractional_scatter": [
        "oracle_truth",
        "tr_KnownCov_Fractional",
        "tr_KnownCov_PredictedScale",
        "tr_KnownCov_ConstantDiag",
        "tr_KnownCov_NoScatter",
        "tr_MaskedDiagGaussian",
        *_PARITY,
    ],
}

_LIBRARY = {
    "oracle_truth": "reference",
    "parity_scipy_logpdf": "scipy",
    "parity_torch_mvn": "torch",
}

_NOTES = {
    "oracle_truth": (
        "true mean and true total covariance (known + intrinsic) scored with "
        "known_covariance_gaussian_nll (model_scale, model_factor, mask)"
    ),
    "tr_KnownCov_ConstantLowRank": (
        "KnownCovarianceGaussianNLL(scatter='constant', rank=k, factor='constant') with the "
        "dense per-row known covariance; matches the design"
    ),
    "tr_KnownCov_Fractional": (
        "KnownCovarianceGaussianNLL(scatter='fractional') with per-row known variances; "
        "matches the design"
    ),
    "tr_KnownCov_PredictedScale": (
        "KnownCovarianceGaussianNLL(scatter='none') with the scatter predicted by the network "
        "([mean, log s] head) and passed as model_scale"
    ),
    "tr_KnownCov_ConstantDiag": (
        "KnownCovarianceGaussianNLL(scatter='constant'), no factor: mis-specified (drops the "
        "correlated intrinsic term; on the fractional design the multiplicative one)"
    ),
    "tr_KnownCov_NoScatter": (
        "KnownCovarianceGaussianNLL(scatter='none'): known covariance alone, intrinsic scatter "
        "ignored (mis-specified; ScatterErr = 1 by construction)"
    ),
    "tr_MaskedDiagGaussian": (
        "GaussianNLLLoss on a [mean, log variance] head with element masks: ignores the known "
        "covariance (scatter errors not defined: its variance is the total one)"
    ),
    "parity_scipy_logpdf": (
        "known_covariance_gaussian_nll vs scipy.stats.multivariate_normal.logpdf on the "
        "sub-setted mean/covariance, float64, no training; chi2/log_det/dof/whitened vs NumPy; "
        "SpeedRatio = scipy row loop / library batch"
    ),
    "parity_torch_mvn": (
        "known_covariance_gaussian_nll vs torch.distributions.MultivariateNormal, float64, no "
        "training; masked rows grouped by mask pattern; SpeedRatio on the fully observed batch"
    ),
}


# ------------------------------------------------------------------ designs
def _truth(design: KCDesign) -> dict[str, np.ndarray]:
    """Design constants: mean-function weights and intrinsic covariance parameters."""
    rng = np.random.default_rng([20261124, design.truth_seed])
    d = design.d
    out = {
        "proj": rng.normal(0.0, 0.7, size=(N_FEATURES, _TRUTH_FEATURES)),
        "shift": rng.normal(0.0, 0.5, size=_TRUTH_FEATURES),
        "mix": rng.normal(0.0, 1.5 / math.sqrt(_TRUTH_FEATURES), size=(_TRUTH_FEATURES, d)),
        "offset": rng.normal(0.0, 0.5, size=d),
    }
    if design.scatter == "fractional":
        out["amplitude"] = np.linspace(1.0, 3.0, d)
        out["fraction"] = np.linspace(0.08, 0.2, d)
        out["floor"] = np.full(d, 0.05)
    else:
        out["floor"] = np.linspace(0.15, 0.35, d)
    if design.rank > 0:
        out["factor"] = rng.normal(0.0, 0.3, size=(d, design.rank))
    return out


def true_mean(design: KCDesign, x: np.ndarray) -> np.ndarray:
    """Noise-free mean ``f(x)`` ``[n, d]`` (positive for the fractional design)."""
    t = _truth(design)
    g = np.tanh(x.astype(np.float64) @ t["proj"] + t["shift"]) @ t["mix"]
    if design.scatter == "fractional":
        return t["amplitude"] * np.exp(0.5 * g)
    return t["offset"] + g


def _draw(design: KCDesign, n: int, rng: np.random.Generator) -> dict[str, Any]:
    t = _truth(design)
    d = design.d
    x = rng.normal(size=(n, N_FEATURES)).astype(np.float32)
    mean = true_mean(design, x)
    if design.dense_known:
        g = rng.normal(size=(n, d, d))
        c0 = g @ g.transpose(0, 2, 1) / d + 0.5 * np.eye(d)
        inv_sd = 1.0 / np.sqrt(np.diagonal(c0, axis1=1, axis2=2))
        sigma = np.exp(rng.uniform(math.log(0.1), math.log(0.6), size=(n, d)))
        scale = sigma * inv_sd
        known_full = c0 * scale[:, :, None] * scale[:, None, :]
        known_full = 0.5 * (known_full + known_full.transpose(0, 2, 1))
        known_dense = known_full
    else:
        sigma = np.exp(rng.uniform(math.log(0.05), math.log(0.3), size=(n, d)))
        known_full = sigma**2
        known_dense = known_full[:, :, None] * np.eye(d)
    if design.scatter == "fractional":
        model_var = (t["fraction"] * mean) ** 2 + t["floor"] ** 2
    else:
        model_var = np.broadcast_to(t["floor"] ** 2, (n, d)).copy()
    factor = t.get("factor")
    total = known_dense + model_var[:, :, None] * np.eye(d)
    if factor is not None:
        total = total + factor @ factor.T
    y_full = mean + np.einsum("nij,nj->ni", np.linalg.cholesky(total), rng.normal(size=(n, d)))
    mask = rng.random(size=(n, d)) >= MISSING_FRACTION
    # A missing measurement has neither a value nor a published covariance.
    y = np.where(mask, y_full, np.nan)
    if design.dense_known:
        known = np.where(mask[:, :, None] & mask[:, None, :], known_full, np.nan)
    else:
        known = np.where(mask, known_full, np.nan)
    return {
        "x": x,
        "y": y,
        "y_full": y_full,
        "mean": mean,
        "mask": mask,
        "known": known,
        "known_full": known_full,
        "model_var": model_var,
        "model_factor": factor,
        "total": total,
    }


def make_data(design: KCDesign, cfg: HarnessConfig) -> dict[str, dict[str, Any]]:
    """Train / validation / test parts of a design, drawn from ``cfg.seed``.

    Each part holds ``x`` (float32), ``y`` (``NaN`` where missing), ``mask``
    (``True`` = observed), ``known`` (covariance ``[n, d, d]`` or variance
    ``[n, d]``, ``NaN`` where missing) and the truth: ``mean``, ``y_full``,
    ``known_full``, ``model_var`` ``[n, d]``, ``model_factor`` ``[d, k]`` or
    ``None`` and the dense ``total`` covariance.
    """
    sizes = _SIZES_SMOKE if cfg.smoke else _SIZES_FULL
    rng = np.random.default_rng([int(cfg.seed), design.truth_seed])
    return {
        part: _draw(design, n, rng) for part, n in zip(("train", "val", "test"), sizes, strict=True)
    }


def _known_kwargs(design: KCDesign, known: Tensor) -> dict[str, Tensor]:
    return {"known_covariance" if design.dense_known else "known_variance": known}


def _tensors(part: dict[str, Any], dev: torch.device, dtype: torch.dtype) -> dict[str, Tensor]:
    return {
        "x": torch.from_numpy(part["x"]).to(dev, dtype),
        "y": torch.from_numpy(part["y"]).to(dev, dtype),
        "mask": torch.from_numpy(part["mask"]).to(dev),
        "known": torch.from_numpy(part["known"]).to(dev, dtype),
    }


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


# ----------------------------------------------------------------- training
@dataclass
class _Spec:
    kind: str  # "known_cov" | "predicted_scale" | "masked_diag"
    net: nn.Module
    loss: nn.Module


def _build(method: str, design: KCDesign, dev: torch.device) -> _Spec:
    d = design.d
    if method == "tr_MaskedDiagGaussian":
        return _Spec("masked_diag", _MLP(N_FEATURES, HIDDEN, 2 * d), GaussianNLLLoss().to(dev))
    if method == "tr_KnownCov_PredictedScale":
        loss: nn.Module = KnownCovarianceGaussianNLL(scatter="none")
        return _Spec("predicted_scale", _MLP(N_FEATURES, HIDDEN, 2 * d), loss.to(dev))
    if method == "tr_KnownCov_ConstantLowRank":
        loss = KnownCovarianceGaussianNLL(
            d, scatter="constant", rank=design.rank, factor="constant", init_floor=INIT_FLOOR
        )
    elif method == "tr_KnownCov_Fractional":
        loss = KnownCovarianceGaussianNLL(
            d, scatter="fractional", init_fraction=INIT_FRACTION, init_floor=INIT_FLOOR
        )
    elif method == "tr_KnownCov_ConstantDiag":
        loss = KnownCovarianceGaussianNLL(d, scatter="constant", init_floor=INIT_FLOOR)
    elif method == "tr_KnownCov_NoScatter":
        loss = KnownCovarianceGaussianNLL(scatter="none")
    else:
        raise ValueError(f"unknown known_covariance method {method!r}")
    return _Spec("known_cov", _MLP(N_FEATURES, HIDDEN, d), loss.to(dev))


def _predicted_scale(raw: Tensor) -> Tensor:
    return torch.exp(raw.clamp(min=-10.0, max=5.0))


def _batch_loss(spec: _Spec, design: KCDesign, b: dict[str, Tensor]) -> Tensor:
    out = spec.net(b["x"])
    if spec.kind == "masked_diag":
        # Element-wise loss: a NaN target would reach the gradient, so zero-fill under the mask.
        return spec.loss(out, torch.nan_to_num(b["y"]), mask=b["mask"])
    known = _known_kwargs(design, b["known"])
    if spec.kind == "predicted_scale":
        mean, raw = out.chunk(2, dim=-1)
        return spec.loss(mean, b["y"], model_scale=_predicted_scale(raw), mask=b["mask"], **known)
    return spec.loss(out, b["y"], mask=b["mask"], **known)


def _train(
    spec: _Spec,
    design: KCDesign,
    train: dict[str, Any],
    val: dict[str, Any],
    cfg: HarnessConfig,
    dev: torch.device,
) -> dict[str, int]:
    """Adam with validation early stopping; the best validation state is restored."""
    budget = min(max(int(cfg.epochs), 1), EPOCHS_SMOKE) if cfg.smoke else EPOCHS_FULL
    batch_size = 64 if cfg.smoke else 128
    groups: list[dict[str, Any]] = [{"params": list(spec.net.parameters()), "lr": cfg.lr}]
    loss_params = [p for p in spec.loss.parameters() if p.requires_grad]
    if loss_params:
        groups.append({"params": loss_params, "lr": LOSS_LR_FACTOR * cfg.lr})
    opt = torch.optim.Adam(groups)
    tr = _tensors(train, dev, torch.float32)
    va = _tensors(val, dev, torch.float32)
    n = tr["x"].shape[0]
    gen = torch.Generator().manual_seed(int(cfg.seed) + 1)
    modules = [spec.net, spec.loss]
    best, best_epoch, best_state, steps, epochs_run = math.inf, -1, None, 0, 0
    for epoch in range(budget):
        for m in modules:
            m.train()
        perm = torch.randperm(n, generator=gen).to(dev)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = _batch_loss(spec, design, {k: v[idx] for k, v in tr.items()})
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at step {steps}")
            loss.backward()
            opt.step()
            steps += 1
        epochs_run = epoch + 1
        for m in modules:
            m.eval()
        with torch.no_grad():
            val_loss = float(_batch_loss(spec, design, va))
        if not math.isfinite(val_loss):
            raise FloatingPointError(f"non-finite validation loss at epoch {epoch}")
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            best_state = [copy.deepcopy(m.state_dict()) for m in modules]
        elif epoch - best_epoch >= PATIENCE:
            break
    if best_state is not None:
        for m, state in zip(modules, best_state, strict=True):
            m.load_state_dict(state)
    for m in modules:
        m.eval()
    return {
        "Epochs": epochs_run,
        "BestEpoch": best_epoch + 1,
        "EpochsBudget": budget,
        "Steps": steps,
        "BatchSize": batch_size,
    }


# --------------------------------------------------------------- evaluation
@torch.no_grad()
def _score(
    spec: _Spec, design: KCDesign, t: dict[str, Tensor]
) -> tuple[KnownCovarianceGaussianResult, Tensor, Tensor | None, Tensor | None]:
    """Per-row result, predicted mean and learned intrinsic terms (float64, CPU)."""
    net = spec.net.to("cpu").double().eval()
    loss = spec.loss.to("cpu").double().eval()
    out = net(t["x"])
    if spec.kind == "masked_diag":
        if not isinstance(loss, GaussianNLLLoss):
            raise TypeError(f"masked_diag expects GaussianNLLLoss, got {type(loss)}")
        mean, log_var = out.chunk(2, dim=-1)
        # The variance GaussianNLLLoss trains: floored in log space.
        var = torch.exp(log_var.clamp(min=math.log(loss.min_variance), max=30.0))
        result = known_covariance_gaussian_nll(
            t["y"] - mean, model_scale=var.sqrt(), mask=t["mask"], return_whitened=True
        )
        return result, mean, None, None
    if not isinstance(loss, KnownCovarianceGaussianNLL):
        raise TypeError(f"{spec.kind} expects KnownCovarianceGaussianNLL, got {type(loss)}")
    known = _known_kwargs(design, t["known"])
    if spec.kind == "predicted_scale":
        mean, raw = out.chunk(2, dim=-1)
        scale = _predicted_scale(raw)
        result = loss.evaluate(
            mean, t["y"], model_scale=scale, mask=t["mask"], return_whitened=True, **known
        )
        return result, mean, scale.square(), None
    result = loss.evaluate(out, t["y"], mask=t["mask"], return_whitened=True, **known)
    variance, factor = loss.model_covariance_terms(out)
    # A constant factor is a view of the parameter: detach it from the graph.
    return (
        result,
        out,
        None if variance is None else variance.detach(),
        None if factor is None else factor.detach(),
    )


def _oracle(design: KCDesign, test: dict[str, Any]) -> KnownCovarianceGaussianResult:
    t = _tensors(test, torch.device("cpu"), _F64)
    factor = test["model_factor"]
    return known_covariance_gaussian_nll(
        t["y"] - torch.from_numpy(test["mean"]),
        model_scale=torch.from_numpy(np.sqrt(test["model_var"])),
        model_factor=None if factor is None else torch.from_numpy(factor),
        mask=t["mask"],
        return_whitened=True,
        **_known_kwargs(design, t["known"]),
    )


def result_metrics(
    result: KnownCovarianceGaussianResult,
    mean: Tensor,
    test: dict[str, Any],
    oracle_nll: float | None,
) -> dict[str, Any]:
    """Likelihood, calibration and point metrics from the per-row result container."""
    if not isinstance(result, KnownCovarianceGaussianResult):
        raise TypeError(f"expected KnownCovarianceGaussianResult, got {type(result)}")
    if result.whitened is None:
        raise ValueError("whitened residuals are required (return_whitened=True)")
    mask = torch.from_numpy(test["mask"])
    dof = result.dof
    active = dof > 0
    if not bool(active.any()):
        raise ValueError("no test row has an observed target")
    nll = float(result.nll[active].mean())
    # Squared whitened residuals are i.i.d. chi-square(1) under an honest covariance.
    w2 = result.whitened.square()[mask]
    chi2 = result.chi2[active].numpy()
    dof_np = dof[active].numpy()
    resid = (torch.from_numpy(test["y"]) - mean)[mask]
    return {
        "NLL": nll,
        "NLLGapToOracle": None if oracle_nll is None else nll - oracle_nll,
        "RMSE": float(resid.square().mean().sqrt()),
        "MeanRMSE": float((mean - torch.from_numpy(test["mean"])).square().mean().sqrt()),
        "Chi2PerDof": float(result.chi2.sum() / dof.sum()),
        "Chi2PerDofSE": float(w2.std() / math.sqrt(w2.numel())),
        "Coverage68": float(np.mean(chi2 <= stats.chi2.ppf(0.68, dof_np))),
        "Coverage95": float(np.mean(chi2 <= stats.chi2.ppf(0.95, dof_np))),
        "MeanLogDetPerDof": float(result.log_det.sum() / dof.sum()),
        "MaxJitter": float(result.jitter.max()),
        "NTest": int(mask.shape[0]),
        "NTestScored": int(active.sum()),
        "NTargets": int(mask.shape[1]),
        "ObservedFraction": float(mask.double().mean()),
    }


def scatter_errors(
    variance: Tensor | None,
    factor: Tensor | None,
    test: dict[str, Any],
    fraction: Tensor | None = None,
    true_fraction: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Relative errors of the learned intrinsic covariance against the design's.

    ``variance`` ``[n, d]`` and ``factor`` ``[n or 1, d, k]`` are the learned
    terms at the test predictions (``None`` = term not modelled, i.e. zero).
    """
    true_var = torch.from_numpy(test["model_var"])
    n, d = true_var.shape
    true_cov = torch.diag_embed(true_var)
    true_low: Tensor | None = None
    if test["model_factor"] is not None:
        f = torch.from_numpy(test["model_factor"])
        true_low = f @ f.mT
        true_cov = true_cov + true_low
    learned_var = torch.zeros(n, d, dtype=_F64) if variance is None else variance.expand(n, d)
    learned_cov = torch.diag_embed(learned_var)
    learned_low = torch.zeros(1, d, d, dtype=_F64) if factor is None else factor @ factor.mT
    learned_cov = learned_cov + learned_low

    def rel(a: Tensor, b: Tensor) -> float:
        num = (a - b).flatten(1).norm(dim=1)
        return float((num / b.flatten(1).norm(dim=1)).mean())

    out: dict[str, float | None] = {
        "ScatterErr": rel(learned_cov, true_cov),
        "DiagScatterErr": rel(learned_var.sqrt(), true_var.sqrt()),
        "FactorCovErr": None if true_low is None else rel(learned_low, true_low.unsqueeze(0)),
        "FractionErr": None,
    }
    if fraction is not None and true_fraction is not None:
        truth = torch.from_numpy(true_fraction)
        out["FractionErr"] = float((fraction - truth).norm() / truth.norm())
    return out


_NO_SCATTER_ERRORS: dict[str, float | None] = {
    "ScatterErr": None,
    "DiagScatterErr": None,
    "FactorCovErr": None,
    "FractionErr": None,
}


# ------------------------------------------------------------------- parity
def parity_problem(design: KCDesign, test: dict[str, Any], n_rows: int) -> dict[str, Any]:
    """Fixed float64 tensors for the numerical parity rows (test residuals at the truth).

    Row 0 has nothing observed and row 1 everything, so both edge cases are
    always present next to the randomly masked rows.
    """
    n = min(n_rows, len(test["x"]))
    mask = test["mask"][:n].copy()
    mask[0] = False
    if n > 1:
        mask[1] = True
    resid_full = (test["y_full"] - test["mean"])[:n]
    known_full = test["known_full"][:n]
    if design.dense_known:
        known = np.where(mask[:, :, None] & mask[:, None, :], known_full, np.nan)
    else:
        known = np.where(mask, known_full, np.nan)
    factor = test["model_factor"]
    return {
        "resid_full": torch.from_numpy(resid_full),
        "resid": torch.from_numpy(np.where(mask, resid_full, np.nan)),
        "known_full": torch.from_numpy(known_full),
        "known": torch.from_numpy(known),
        "scale": torch.from_numpy(np.sqrt(test["model_var"][:n])),
        "factor": None if factor is None else torch.from_numpy(factor),
        "mask": torch.from_numpy(mask),
        "total": test["total"][:n],
    }


def scipy_masked_nll(resid: np.ndarray, total: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Reference per-row NLL: scipy ``logpdf`` of the observed sub-vector (0 if none observed)."""
    out = np.zeros(resid.shape[0])
    for i in range(resid.shape[0]):
        o = mask[i]
        if not o.any():
            continue
        cov = total[i][np.ix_(o, o)]
        out[i] = -stats.multivariate_normal.logpdf(
            resid[i][o], mean=np.zeros(int(o.sum())), cov=cov
        )
    return out


def _numpy_masked_parts(
    resid: np.ndarray, total: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reference ``chi2`` and ``log_det`` of the observed block (NumPy solve / slogdet)."""
    chi2, log_det = np.zeros(resid.shape[0]), np.zeros(resid.shape[0])
    for i in range(resid.shape[0]):
        o = mask[i]
        if not o.any():
            continue
        cov = total[i][np.ix_(o, o)]
        r = resid[i][o]
        chi2[i] = r @ np.linalg.solve(cov, r)
        log_det[i] = np.linalg.slogdet(cov)[1]
    return chi2, log_det


def _max_rel(diff: np.ndarray, ref: np.ndarray) -> float:
    nonzero = np.abs(ref) > 0
    if not nonzero.any():
        return 0.0
    return float((np.abs(diff[nonzero]) / np.abs(ref[nonzero])).max())


def _best_time(fn: Any, dev: torch.device, repeats: int = 3) -> float:
    fn()
    best = math.inf
    for _ in range(repeats):
        _sync(dev)
        t0 = perf_counter()
        fn()
        _sync(dev)
        best = min(best, perf_counter() - t0)
    return best


def _parity_device() -> torch.device:
    dev = current_device()
    return torch.device("cpu") if dev.type == "mps" else dev  # float64 is not available on MPS


def _to(p: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    return {k: v.to(dev) if isinstance(v, Tensor) else v for k, v in p.items()}


def _library_masked(
    design: KCDesign, p: dict[str, Any], return_whitened: bool = False
) -> KnownCovarianceGaussianResult:
    return known_covariance_gaussian_nll(
        p["resid"],
        model_scale=p["scale"],
        model_factor=p["factor"],
        mask=p["mask"],
        return_whitened=return_whitened,
        **_known_kwargs(design, p["known"]),
    )


def _scipy_parity(design: KCDesign, test: dict[str, Any], n_rows: int) -> dict[str, Any]:
    cpu = parity_problem(design, test, n_rows)
    dev = _parity_device()
    p = _to(cpu, dev)
    resid, mask, total = cpu["resid"].numpy(), cpu["mask"].numpy(), cpu["total"]

    result = _library_masked(design, p, return_whitened=True)
    if result.whitened is None:
        raise ValueError("whitened residuals were requested and not returned")
    t0 = perf_counter()
    ref = scipy_masked_nll(resid, total, mask)
    t_ref = perf_counter() - t0
    t_lib = _best_time(lambda: _library_masked(design, p), dev)
    ref_chi2, ref_log_det = _numpy_masked_parts(resid, total, mask)

    nll = result.nll.cpu().numpy()
    whitened = result.whitened.cpu()
    by_class = KnownCovarianceGaussianNLL(reduction="none")(
        torch.zeros_like(p["resid"]),
        p["resid"],
        model_scale=p["scale"],
        model_factor=p["factor"],
        mask=p["mask"],
        **_known_kwargs(design, p["known"]),
    )
    return {
        "MaxAbsDiff": float(np.abs(nll - ref).max()),
        "MaxRelDiff": _max_rel(nll - ref, ref),
        "SpeedRatio": t_ref / t_lib,
        "Chi2MaxAbsDiff": float(np.abs(result.chi2.cpu().numpy() - ref_chi2).max()),
        "LogDetMaxAbsDiff": float(np.abs(result.log_det.cpu().numpy() - ref_log_det).max()),
        "DofMismatches": int((result.dof.cpu().numpy() != mask.sum(-1)).sum()),
        "WhitenedMaxAbsDiff": float(np.abs(whitened.square().sum(-1).numpy() - ref_chi2).max()),
        "WhitenedMaxAbsMasked": float(whitened[~cpu["mask"]].abs().max()),
        "ClassMaxAbsDiff": float(np.abs(by_class.cpu().numpy() - ref).max()),
        "MaxJitter": float(result.jitter.max()),
        "NRows": int(mask.shape[0]),
        "NRowsWithMissing": int((~mask.all(-1)).sum()),
        "NRowsEmpty": int((~mask.any(-1)).sum()),
        "Reference_s": t_ref,
        "Library_s": t_lib,
    }


def _assemble_total(design: KCDesign, p: dict[str, Any]) -> Tensor:
    known = p["known_full"] if design.dense_known else torch.diag_embed(p["known_full"])
    total = known + torch.diag_embed(p["scale"].square())
    if p["factor"] is not None:
        total = total + p["factor"] @ p["factor"].mT
    return total


def _mvn_masked_nll(design: KCDesign, p: dict[str, Any]) -> tuple[Tensor, int]:
    """``MultivariateNormal`` NLL of each row's observed sub-vector, one call per mask pattern."""
    from torch.distributions import MultivariateNormal

    total = _assemble_total(design, p)
    mask = p["mask"]
    d = mask.shape[1]
    codes = (mask.long() << torch.arange(d, device=mask.device)).sum(-1)
    out = torch.zeros(mask.shape[0], dtype=_F64, device=mask.device)
    patterns = torch.unique(codes)
    for code in patterns.tolist():
        if code == 0:
            continue
        rows = torch.nonzero(codes == code).squeeze(-1)
        obs = torch.nonzero(mask[rows[0]]).squeeze(-1)
        sub = total[rows][:, obs][:, :, obs]
        dist = MultivariateNormal(torch.zeros_like(sub[:, 0]), covariance_matrix=sub)
        out[rows] = -dist.log_prob(p["resid"][rows][:, obs])
    return out, int(patterns.numel())


def _torch_parity(design: KCDesign, test: dict[str, Any], n_rows: int) -> dict[str, Any]:
    from torch.distributions import MultivariateNormal

    dev = _parity_device()
    p = _to(parity_problem(design, test, n_rows), dev)
    known_full = _known_kwargs(design, p["known_full"])

    def library_full() -> Tensor:
        return known_covariance_gaussian_nll(
            p["resid_full"], model_scale=p["scale"], model_factor=p["factor"], **known_full
        ).nll

    def mvn_full() -> Tensor:
        total = _assemble_total(design, p)
        dist = MultivariateNormal(torch.zeros_like(p["resid_full"]), covariance_matrix=total)
        return -dist.log_prob(p["resid_full"])

    with torch.no_grad():
        lib_full, ref_full = library_full().cpu().numpy(), mvn_full().cpu().numpy()
        lib_masked = _library_masked(design, p).nll.cpu().numpy()
        ref_masked_t, n_patterns = _mvn_masked_nll(design, p)
        ref_masked = ref_masked_t.cpu().numpy()
        t_lib = _best_time(library_full, dev)
        t_ref = _best_time(mvn_full, dev)
        t_lib_masked = _best_time(lambda: _library_masked(design, p), dev)
        t_ref_masked = _best_time(lambda: _mvn_masked_nll(design, p), dev)
    diff_full, diff_masked = lib_full - ref_full, lib_masked - ref_masked
    return {
        "MaxAbsDiff": float(max(np.abs(diff_full).max(), np.abs(diff_masked).max())),
        "MaxRelDiff": max(_max_rel(diff_full, ref_full), _max_rel(diff_masked, ref_masked)),
        "SpeedRatio": t_ref / t_lib,
        "MaxAbsDiffFull": float(np.abs(diff_full).max()),
        "MaxAbsDiffMasked": float(np.abs(diff_masked).max()),
        "SpeedRatioMasked": t_ref_masked / t_lib_masked,
        "NRows": int(lib_full.shape[0]),
        "NMaskPatterns": n_patterns,
        "Reference_s": t_ref,
        "Library_s": t_lib,
    }


# -------------------------------------------------------------------- suite
class KnownCovarianceSuite(HarnessRunner):
    """Known-plus-learned covariance Gaussian NLL on known-truth multi-target designs."""

    @property
    def name(self) -> str:
        return "known_covariance"

    @property
    def description(self) -> str:
        return (
            "Gaussian NLL with per-row known covariance plus learned model covariance "
            "(masked targets marginalised): matched vs mis-specified scatter, masked diagonal "
            "Gaussian baseline, oracle bound, scipy / torch MultivariateNormal parity"
        )

    @property
    def supported_datasets(self) -> list[str]:
        return list(DESIGNS)

    def methods(self) -> list[str]:
        return list(dict.fromkeys(m for ms in _METHODS_BY_DATASET.values() for m in ms))

    def library_name(self, method: str) -> str:
        return _LIBRARY.get(method, "torchregress")

    def library_version(self, method: str) -> str:
        library = self.library_name(method)
        if library == "torchregress":
            import torchregress

            return str(torchregress.__version__)
        if library == "scipy":
            import scipy

            return str(scipy.__version__)
        if library == "torch":
            return str(torch.__version__)
        return ""

    def method_notes(self, method: str) -> str:
        return _NOTES.get(method, "")

    # ------------------------------------------------------------------
    # One row per (method, design)
    # ------------------------------------------------------------------

    def _run_method(
        self,
        method: str,
        design: KCDesign,
        data: dict[str, dict[str, Any]],
        cfg: HarnessConfig,
        oracle_nll: float | None,
    ) -> dict[str, Any]:
        test = data["test"]
        if method == "oracle_truth":
            t0 = perf_counter()
            result = _oracle(design, test)
            mean = torch.from_numpy(test["mean"])
            metrics = result_metrics(result, mean, test, None)
            metrics["NLLGapToOracle"] = 0.0
            variance = torch.from_numpy(test["model_var"])
            factor = test["model_factor"]
            errors = scatter_errors(
                variance, None if factor is None else torch.from_numpy(factor).unsqueeze(0), test
            )
            return {**metrics, **errors, "train_s": 0.0, "eval_s": perf_counter() - t0}
        if method in _PARITY:
            n_rows = _PARITY_ROWS_SMOKE if cfg.smoke else _PARITY_ROWS_FULL
            t0 = perf_counter()
            parity = _scipy_parity if method == "parity_scipy_logpdf" else _torch_parity
            out = parity(design, test, n_rows)
            return {**out, "train_s": 0.0, "eval_s": perf_counter() - t0}

        dev = current_device()
        spec = _build(method, design, dev)
        _sync(dev)
        t0 = perf_counter()
        info = _train(spec, design, data["train"], data["val"], cfg, dev)
        _sync(dev)
        train_s = perf_counter() - t0
        t1 = perf_counter()
        result, mean, variance, factor = _score(
            spec, design, _tensors(test, torch.device("cpu"), _F64)
        )
        metrics = result_metrics(result, mean, test, oracle_nll)
        eval_s = perf_counter() - t1
        if spec.kind == "masked_diag":
            errors = dict(_NO_SCATTER_ERRORS)
        else:
            log_fraction = getattr(spec.loss, "log_fraction", None)
            errors = scatter_errors(
                variance,
                factor,
                test,
                None if log_fraction is None else log_fraction.detach().exp(),
                _truth(design).get("fraction"),
            )
        return {
            **metrics,
            **errors,
            **info,
            "NTrain": len(data["train"]["x"]),
            "train_s": train_s,
            "eval_s": eval_s,
        }

    def run(
        self,
        dataset_name: str = "",
        config: HarnessConfig | None = None,
        splits: dict[str, np.ndarray] | None = None,
        *,
        scenario_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Generate the design (``splits`` is ignored) and return one row per method."""
        del splits, scenario_name
        cfg = config or HarnessConfig()
        design = DESIGNS.get(dataset_name)
        methods = _METHODS_BY_DATASET.get(dataset_name, self.methods())
        data = make_data(design, cfg) if design is not None else None
        failed = {"RMSE": None, "NLL": None, "train_s": None, "eval_s": None}
        oracle_nll: float | None = None
        rows: list[dict[str, Any]] = []
        for method in methods:
            set_harness_seed(cfg.seed)
            base = {
                "Method": f"{self.name}/{method}",
                "Library": self.library_name(method),
                "LibraryVersion": self.library_version(method),
                "Dataset": dataset_name,
                "Suite": self.name,
                "SourceURL": _SOURCE,
                "SyntheticFallback": False,  # synthetic by design: known mean and covariance
                "Device": str(current_device()),
            }
            if design is None or data is None:
                note = f"failed: unknown design {dataset_name!r}"
                rows.append({**base, **failed, "Notes": note})
                continue
            try:
                metrics = self._run_method(method, design, data, cfg, oracle_nll)
                if method == "oracle_truth":
                    oracle_nll = float(metrics["NLL"])
                rows.append({**base, **metrics, "Notes": self.method_notes(method)})
            except Exception as exc:  # noqa: BLE001 — one method failing must not drop the rest
                rows.append({**base, **failed, "Notes": f"failed: {type(exc).__name__}: {exc}"})
        return rows

    # HarnessRunner abstract surface (unused: custom run drives everything).
    def fit(self, method: str, splits: dict[str, np.ndarray], config: HarnessConfig) -> Any:
        raise NotImplementedError("known_covariance uses custom run()")

    def predict(
        self, method: str, model_state: Any, X_test: np.ndarray, config: HarnessConfig
    ) -> dict[str, np.ndarray]:
        raise NotImplementedError("known_covariance uses custom run()")

    def evaluate(
        self,
        method: str,
        predictions: dict[str, np.ndarray],
        y_test: np.ndarray,
        config: HarnessConfig,
    ) -> dict[str, float]:
        raise NotImplementedError("known_covariance uses custom run()")

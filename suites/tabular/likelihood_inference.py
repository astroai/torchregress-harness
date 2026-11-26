"""Likelihood-inference suite: maximum-likelihood estimates and profile intervals.

Benchmarks ``torchregress.inference.likelihood`` (``maximize_score``,
``profile_interval``, ``likelihood_ratio_statistic``, ``wilks_threshold`` and
the ``flow_score`` / ``ratio_classifier_score`` adapters) against closed-form
answers, ``scipy.optimize`` and iminuit (MIGRAD / HESSE / MINOS) in a pull
study: each Monte Carlo replication draws a fresh data set from a model with
known parameters, every method returns an estimate, a symmetric error and
intervals at 68.27%, 90% and 95%, and the suite summarises them over
replications.

Designs are generated in-suite (synthetic by design, known truth); every
numerical method searches the same parameter box:

* ``lik_gaussian_mu_sigma`` - i.i.d. Gaussian, n = 1000, parameters
  ``(mu, sigma)``.  Closed-form MLE and Fisher errors; the profile interval of
  ``mu`` is closed form, that of ``sigma`` a scalar root.
* ``lik_exponential_small_n`` - exponential lifetime ``tau``, n = 20, a
  strongly asymmetric likelihood.  Profile endpoints are the roots of
  ``n [ln(tau / tau_hat) + tau_hat / tau - 1] = Delta``.
* ``lik_bivariate_mean`` - mean of a bivariate Gaussian with known covariance,
  n = 200.  Per-parameter profile intervals plus the joint two-parameter
  likelihood-ratio region, whose exact boundary is an ellipse (chi2, 2 dof).
* ``lik_hetero_line_masked`` - straight line with known heteroscedastic
  errors, n = 100, 20% of the responses missing (NaN, flagged by a mask
  column).  Reference: closed-form weighted least squares on the kept points.

Methods (one row per method per design):

* ``tr_MaximizeScore_Profile`` - ``maximize_score`` + ``profile_interval`` on
  the analytic log-likelihood written in torch, all replications in one
  batched call (one row of ``x`` per replication).
* ``tr_FlowScore`` - a conditional flow ``p(x_i | theta)`` trained on prior
  simulations with ``NormalizingFlowLoss`` and wrapped by ``flow_score``; the
  data-set score is the sum over the i.i.d. observations.
* ``tr_RatioClassifierScore`` - the same with a ratio classifier trained with
  ``NeuralRatioLoss`` and wrapped by ``ratio_classifier_score``.
* ``closed_form_reference`` - the analytic answers above.
* ``scipy_optimize`` - ``scipy.optimize.minimize`` (trust-constr) for the
  estimate and a ``brentq`` root of the numerically profiled negative
  log-likelihood.
* ``iminuit_MIGRAD_MINOS`` - ``Minuit`` with ``errordef = 0.5``: MIGRAD
  estimate, HESSE error, MINOS intervals.

Metrics, over replications.  The plain columns pool the parameters of the
design (all are of order one); the first eight metrics also have one column
per parameter, ``<Metric>_p<j>``, in the order of the ``Parameters`` column:

* ``Bias``, ``RMSE`` - estimate vs truth.
* ``PullMean``, ``PullWidth`` - mean and standard deviation of
  ``(estimate - truth) / error`` (0 and 1 for an unbiased estimate with honest
  errors).  ``error`` is the Fisher error for the reference, the HESSE error
  for iminuit, and half the 68.27% interval width for torchregress and scipy
  (neither reports a symmetric error).
* ``Coverage68``, ``Coverage90``, ``Coverage95`` - fraction of intervals that
  contain the truth; ``Width68`` - mean 68.27% interval width.
* ``EstDiffVsReference``, ``EndpointDiffVsReference`` - largest absolute
  difference to ``closed_form_reference`` on the same replications (estimates;
  interval endpoints over the three levels).
* ``AtBoundFraction`` - fraction of intervals with an endpoint on the box.
* ``lik_bivariate_mean`` only: ``JointCoverage68`` / ``JointCoverage95`` of the
  two-parameter Wilks region.  On the ``tr_MaximizeScore_Profile`` row also
  ``JointStatDiffVsReference`` (``likelihood_ratio_statistic`` at the truth and
  on a bank of points of the exact ellipse, vs the exact value) and
  ``WilksThresholdErr`` (largest ``|wilks_threshold(level, df) -
  chi2.ppf(level, df) / 2|`` over a grid of levels and 1 to 10 dof).
* ``train_s`` - mean seconds per fit (estimate and all intervals of one
  replication).  Learned rows report the one-off training of the amortized
  score separately as ``amortized_train_s``.

Caveats:

* Wilks thresholds are asymptotic: at n = 20 the exponential design is not
  expected to cover exactly, and the closed-form row shows by how much.
* The learned rows run on ``lik_gaussian_mu_sigma`` only (``skipped`` rows
  elsewhere) and on fewer replications.  The per-observation score is summed
  over 1000 observations, so an error of the learned log-density that is small
  per observation is amplified in the data-set likelihood: these rows measure
  the learned-likelihood route end to end, not the optimizer.  Smoke mode
  trains for a few steps only and its learned rows are not meaningful.
* The parameter box is part of the problem for every box-constrained method
  (torchregress, scipy profile, iminuit limits); the closed form ignores it.
  ``AtBoundFraction`` shows when an interval was cut by the box.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import torch
from scipy.optimize import brentq
from scipy.stats import chi2
from torch import Tensor
from torchregress.inference import (
    ProfileInterval,
    ScoreMaximum,
    flow_score,
    likelihood_ratio_statistic,
    maximize_score,
    profile_interval,
    ratio_classifier_score,
    wilks_threshold,
)

from harness.core import set_harness_seed
from harness.devices import current_device
from harness.runners import HarnessConfig, HarnessRunner

N_REPLICATIONS = 200
N_REPLICATIONS_SMOKE = 10
N_REPLICATIONS_LEARNED = 50
N_REPLICATIONS_LEARNED_SMOKE = 2

#: Confidence levels of the per-parameter intervals and their column tags.
LEVELS: tuple[float, ...] = (0.6827, 0.90, 0.95)
LEVEL_TAGS: tuple[str, ...] = ("68", "90", "95")
#: Levels of the joint region (indices into ``LEVELS``).
JOINT_LEVELS: tuple[int, ...] = (0, 2)

#: Training budget of the learned scores: (steps, batch size).
LEARNED_BUDGET = (3000, 2048)
LEARNED_BUDGET_SMOKE = (60, 256)
LEARNED_LR = 2e-3
LEARNED_HIDDEN = (64, 64)
LEARNED_NEGATIVES = 4
LEARNED_CANDIDATES = 64

#: Tensor elements per score call (bounds the memory of one chunk).
_CHUNK_ELEMENTS = 2**22
_CHUNK_ELEMENTS_LEARNED = 2**17

ScoreFn = Callable[[Tensor, Tensor], Tensor]

_LEARNED = ("tr_FlowScore", "tr_RatioClassifierScore")
_METHODS = [
    "tr_MaximizeScore_Profile",
    *_LEARNED,
    "closed_form_reference",
    "scipy_optimize",
    "iminuit_MIGRAD_MINOS",
]


@dataclass(frozen=True)
class Fit:
    """Estimates and intervals; a leading replication axis is added by ``_stack``."""

    estimate: np.ndarray  # [..., P]
    error: np.ndarray  # [..., P] symmetric error
    lower: np.ndarray  # [..., L, P] interval endpoints per level
    upper: np.ndarray  # [..., L, P]
    at_bound: np.ndarray  # [..., L, P] an endpoint lies on the box
    lam_truth: np.ndarray  # [...] likelihood-ratio statistic of the truth


def _stack(fits: list[Fit]) -> Fit:
    return Fit(*(np.stack([getattr(f, name) for f in fits]) for name in Fit.__dataclass_fields__))


def _delta(level: float, df: int = 1) -> float:
    """Log-likelihood drop of a level-``level`` region (scipy, not torchregress)."""
    return 0.5 * float(chi2.ppf(level, df))


def _deviance_roots(
    deviance: Callable[[float], float], estimate: float, delta: float
) -> tuple[float, float]:
    """Both roots of ``deviance(t) = delta`` for a positive scale parameter."""

    def gap(t: float) -> float:
        return deviance(t) - delta

    eps = 4.0 * np.finfo(float).eps
    lower = brentq(gap, 1e-2 * estimate, estimate, xtol=1e-15, rtol=eps)
    upper = brentq(gap, estimate, 1e2 * estimate, xtol=1e-15, rtol=eps)
    return float(lower), float(upper)


# ---------------------------------------------------------------------------
# Designs: draw, torch score, numpy negative log-likelihood, closed form
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LikelihoodDesign:
    """A parametric model with known truth and closed-form likelihood inference.

    ``draw(rng, n, truth)`` returns one data set ``[n, ...]``; ``score`` is the
    batched torch log-likelihood ``(theta [M, P], x [M, n, ...]) -> [M]``;
    ``nll`` the numpy negative log-likelihood of one data set; ``closed_form``
    returns ``(estimate [P], fisher_error [P], lower [L, P], upper [L, P])``.
    ``simulate`` draws one observation per row of ``theta`` (learned rows).
    """

    name: str
    params: tuple[str, ...]
    truth: tuple[float, ...]
    bounds: tuple[tuple[float, float], ...]
    n: int
    draw: Callable[[np.random.Generator, int, tuple[float, ...]], np.ndarray]
    score: ScoreFn
    nll: Callable[[np.ndarray, np.ndarray], float]
    closed_form: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    joint: bool = False
    simulate: Callable[[Tensor, torch.Generator], Tensor] | None = None


def _symmetric_intervals(
    estimate: np.ndarray, error: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact profile intervals of a Gaussian-linear model: ``est -+ sqrt(2 Delta) se``."""
    half = np.array([math.sqrt(2.0 * _delta(level)) for level in LEVELS])[:, None] * error
    return estimate, error, estimate - half, estimate + half


# --- 1. i.i.d. Gaussian, (mu, sigma) ---------------------------------------


def _draw_gaussian(rng: np.random.Generator, n: int, truth: tuple[float, ...]) -> np.ndarray:
    return rng.normal(truth[0], truth[1], size=n)


def _score_gaussian(theta: Tensor, x: Tensor) -> Tensor:
    mu, sigma = theta[:, :1], theta[:, 1:2]
    return (-torch.log(sigma) - 0.5 * ((x - mu) / sigma) ** 2).sum(dim=1)


def _nll_gaussian(theta: np.ndarray, x: np.ndarray) -> float:
    mu, sigma = theta
    return float(x.size * np.log(sigma) + 0.5 * np.sum((x - mu) ** 2) / sigma**2)


def _closed_form_gaussian(
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = x.size
    mu, s = float(x.mean()), float(x.std())  # MLE: ddof = 0
    lower, upper = [], []
    for level in LEVELS:
        delta = _delta(level)
        # Profile over sigma: lambda(mu) = n/2 ln(1 + (mu - mu_hat)^2 / s^2).
        half = s * math.sqrt(math.expm1(2.0 * delta / n))
        # Profile over mu (mu = mu_hat): lambda(sigma) = n [ln(sigma/s) + s^2/(2 sigma^2) - 1/2].
        s_lo, s_hi = _deviance_roots(
            lambda t: n * (math.log(t / s) + 0.5 * (s / t) ** 2 - 0.5), s, delta
        )
        lower.append([mu - half, s_lo])
        upper.append([mu + half, s_hi])
    error = np.array([s / math.sqrt(n), s / math.sqrt(2.0 * n)])
    return np.array([mu, s]), error, np.array(lower), np.array(upper)


def _simulate_gaussian(theta: Tensor, generator: torch.Generator) -> Tensor:
    return theta[:, :1] + theta[:, 1:2] * torch.randn(theta.shape[0], 1, generator=generator)


# --- 2. exponential lifetime, small n --------------------------------------


def _draw_exponential(rng: np.random.Generator, n: int, truth: tuple[float, ...]) -> np.ndarray:
    return rng.exponential(truth[0], size=n)


def _score_exponential(theta: Tensor, x: Tensor) -> Tensor:
    tau = theta[:, 0]
    return -x.shape[1] * torch.log(tau) - x.sum(dim=1) / tau


def _nll_exponential(theta: np.ndarray, x: np.ndarray) -> float:
    return float(x.size * np.log(theta[0]) + x.sum() / theta[0])


def _closed_form_exponential(
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = x.size
    tau = float(x.mean())
    roots = [
        _deviance_roots(lambda t: n * (math.log(t / tau) + tau / t - 1.0), tau, _delta(level))
        for level in LEVELS
    ]
    lower = np.array([[lo] for lo, _ in roots])
    upper = np.array([[hi] for _, hi in roots])
    return np.array([tau]), np.array([tau / math.sqrt(n)]), lower, upper


# --- 3. bivariate Gaussian mean, known covariance ---------------------------

_BIV_COV = np.array([[1.0, 0.6], [0.6, 2.0]])
_BIV_PREC = np.linalg.inv(_BIV_COV)


def _draw_bivariate(rng: np.random.Generator, n: int, truth: tuple[float, ...]) -> np.ndarray:
    return rng.multivariate_normal(np.asarray(truth), _BIV_COV, size=n)


def _score_bivariate(theta: Tensor, x: Tensor) -> Tensor:
    resid = x - theta[:, None, :]
    precision = torch.as_tensor(_BIV_PREC, dtype=x.dtype, device=x.device)
    return -0.5 * ((resid @ precision) * resid).sum(dim=(1, 2))


def _nll_bivariate(theta: np.ndarray, x: np.ndarray) -> float:
    resid = x - theta
    return float(0.5 * np.einsum("ni,ij,nj->", resid, _BIV_PREC, resid))


def _closed_form_bivariate(
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return _symmetric_intervals(x.mean(axis=0), np.sqrt(np.diag(_BIV_COV) / x.shape[0]))


# --- 4. straight line, known heteroscedastic errors, masked responses -------


def _draw_line(rng: np.random.Generator, n: int, truth: tuple[float, ...]) -> np.ndarray:
    """Columns ``(t, y, sigma, mask)``; masked responses are NaN (mask = 0)."""
    t = rng.uniform(0.0, 4.0, size=n)
    sigma = rng.uniform(0.3, 1.5, size=n)
    y = truth[0] + truth[1] * t + sigma * rng.normal(size=n)
    mask = np.ones(n)
    mask[rng.choice(n, size=n // 5, replace=False)] = 0.0
    y[mask == 0.0] = np.nan
    return np.stack([t, y, sigma, mask], axis=1)


def _score_line(theta: Tensor, data: Tensor) -> Tensor:
    t, y, sigma, mask = data.unbind(dim=2)
    keep = mask > 0.5
    # Zero-fill the missing responses before they enter the graph: a NaN in a
    # masked-out branch still poisons the gradient.
    resid = (torch.where(keep, y, torch.zeros_like(y)) - theta[:, :1] - theta[:, 1:2] * t) / sigma
    return -0.5 * torch.where(keep, resid**2, torch.zeros_like(resid)).sum(dim=1)


def _nll_line(theta: np.ndarray, data: np.ndarray) -> float:
    t, y, sigma = data[data[:, 3] > 0.5, :3].T
    return float(0.5 * np.sum(((y - theta[0] - theta[1] * t) / sigma) ** 2))


def _closed_form_line(
    data: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t, y, sigma = data[data[:, 3] > 0.5, :3].T
    design = np.stack([np.ones_like(t), t], axis=1) / sigma[:, None]
    covariance = np.linalg.inv(design.T @ design)
    estimate = covariance @ (design.T @ (y / sigma))
    return _symmetric_intervals(estimate, np.sqrt(np.diag(covariance)))


DESIGNS: dict[str, LikelihoodDesign] = {
    d.name: d
    for d in (
        LikelihoodDesign(
            "lik_gaussian_mu_sigma",
            params=("mu", "sigma"),
            truth=(1.0, 2.0),
            bounds=((0.0, 2.0), (1.0, 3.0)),
            n=1000,
            draw=_draw_gaussian,
            score=_score_gaussian,
            nll=_nll_gaussian,
            closed_form=_closed_form_gaussian,
            simulate=_simulate_gaussian,
        ),
        LikelihoodDesign(
            "lik_exponential_small_n",
            params=("tau",),
            truth=(2.0,),
            bounds=((0.2, 20.0),),
            n=20,
            draw=_draw_exponential,
            score=_score_exponential,
            nll=_nll_exponential,
            closed_form=_closed_form_exponential,
        ),
        LikelihoodDesign(
            "lik_bivariate_mean",
            params=("mu1", "mu2"),
            truth=(0.5, -1.0),
            bounds=((-5.0, 5.0), (-5.0, 5.0)),
            n=200,
            draw=_draw_bivariate,
            score=_score_bivariate,
            nll=_nll_bivariate,
            closed_form=_closed_form_bivariate,
            joint=True,
        ),
        LikelihoodDesign(
            "lik_hetero_line_masked",
            params=("intercept", "slope"),
            truth=(1.0, 2.0),
            bounds=((-10.0, 10.0), (-10.0, 10.0)),
            n=100,
            draw=_draw_line,
            score=_score_line,
            nll=_nll_line,
            closed_form=_closed_form_line,
        ),
    )
}


# ---------------------------------------------------------------------------
# Monte Carlo summary
# ---------------------------------------------------------------------------


def summarize(
    fit: Fit,
    truth: tuple[float, ...],
    reference: Fit | None = None,
    joint_thresholds: tuple[float, ...] | None = None,
) -> dict[str, float]:
    """Pull-study summary of ``fit`` ``[R, ...]`` for known ``truth``.

    Each metric is pooled over parameters (key ``Metric``) and given per
    parameter (key ``Metric_p<j>``).  ``reference`` adds the differences to the
    closed form; ``joint_thresholds`` (one per ``JOINT_LEVELS``) the coverage
    of the joint region ``lam_truth <= threshold``.
    """
    theta = np.asarray(truth, dtype=float)
    error = fit.estimate - theta
    pull = error / fit.error
    covered = (fit.lower <= theta) & (theta <= fit.upper)  # [R, L, P]
    width68 = fit.upper[:, 0] - fit.lower[:, 0]
    spread = (lambda a: float(a.std(ddof=1))) if len(error) > 1 else (lambda a: float("nan"))

    def block(cols: slice | int) -> dict[str, float]:
        out = {
            "Bias": float(error[:, cols].mean()),
            "RMSE": float(np.sqrt(np.mean(error[:, cols] ** 2))),
            "PullMean": float(pull[:, cols].mean()),
            "PullWidth": spread(pull[:, cols]),
        }
        for level, tag in enumerate(LEVEL_TAGS):
            out[f"Coverage{tag}"] = float(covered[:, level, cols].mean())
        out["Width68"] = float(width68[:, cols].mean())
        return out

    out = block(slice(None))
    for j in range(theta.size):
        out.update({f"{key}_p{j}": value for key, value in block(j).items()})
    out["AtBoundFraction"] = float(fit.at_bound.mean())
    if reference is not None:
        out["EstDiffVsReference"] = float(np.abs(fit.estimate - reference.estimate).max())
        out["EndpointDiffVsReference"] = float(
            max(
                np.abs(fit.lower - reference.lower).max(),
                np.abs(fit.upper - reference.upper).max(),
            )
        )
    if joint_thresholds is not None:
        for level, threshold in zip(JOINT_LEVELS, joint_thresholds, strict=True):
            out[f"JointCoverage{LEVEL_TAGS[level]}"] = float(np.mean(fit.lam_truth <= threshold))
    return out


def wilks_threshold_error() -> float:
    """Largest ``|wilks_threshold(level, df) - chi2.ppf(level, df) / 2|`` on a grid."""
    levels = (0.01, 0.5, 0.6827, 0.9, 0.95, 0.9545, 0.99, 0.9973, 0.999999)
    return max(
        abs(wilks_threshold(level, df) - _delta(level, df))
        for level in levels
        for df in range(1, 11)
    )


def _device() -> torch.device:
    """Harness device; float64 is unavailable on MPS, which falls back to the host."""
    device = current_device()
    return torch.device("cpu") if device.type == "mps" else device


def _chunk_size(rows: Tensor, budget: int) -> int:
    """Rows per score call so that one call handles about ``budget`` elements."""
    return max(1, budget // max(1, rows[0].numel()))


class LikelihoodInferenceSuite(HarnessRunner):
    """torchregress likelihood inference vs closed form, scipy and iminuit (pull study)."""

    @property
    def name(self) -> str:
        return "likelihood_inference"

    @property
    def description(self) -> str:
        return (
            "MLE + profile-likelihood intervals from score functions: torchregress vs "
            "closed form / scipy / iminuit MINOS (bias, pulls, coverage)"
        )

    @property
    def supported_datasets(self) -> list[str]:
        return list(DESIGNS)

    def methods(self) -> list[str]:
        return list(_METHODS)

    def library_name(self, method: str) -> str:
        if method.startswith("tr_"):
            return "torchregress"
        if method == "closed_form_reference":
            return "reference"
        return method.split("_", 1)[0].lower()

    def library_version(self, method: str) -> str:
        from importlib.metadata import PackageNotFoundError, version

        library = self.library_name(method)
        if library == "reference":
            return ""
        try:
            return version(library)
        except PackageNotFoundError:
            return "not installed"

    def method_notes(self, method: str) -> str:
        learned = (
            f"on {N_REPLICATIONS_LEARNED} replications ({N_REPLICATIONS_LEARNED_SMOKE} in smoke "
            f"mode); {LEARNED_BUDGET[0]} Adam steps of {LEARNED_BUDGET[1]} prior simulations "
            f"({LEARNED_BUDGET_SMOKE[0]} x {LEARNED_BUDGET_SMOKE[1]} in smoke mode: not "
            "meaningful); data-set score = sum of the per-observation score; maximize_score "
            f"with n_candidates={LEARNED_CANDIDATES}; error = half the 68.27% interval"
        )
        return {
            "tr_MaximizeScore_Profile": (
                "maximize_score + profile_interval on the analytic torch log-likelihood, all "
                "replications in one batched call; wilks_threshold(level) thresholds; "
                "error = half the 68.27% interval"
            ),
            "tr_FlowScore": (
                "flow_score of a 1-transform affine flow p(x_i | theta) (create_flow_model "
                f"'maf', SiLU) trained with NormalizingFlowLoss; {learned}"
            ),
            "tr_RatioClassifierScore": (
                "ratio_classifier_score of a build_ratio_classifier MLP trained with "
                f"NeuralRatioLoss (bce, {LEARNED_NEGATIVES} prior negatives); {learned}"
            ),
            "closed_form_reference": (
                "analytic MLE, Fisher error and profile-likelihood endpoints (box ignored)"
            ),
            "scipy_optimize": (
                "scipy.optimize.minimize trust-constr (finite-difference gradient) from the box "
                "centre; brentq root of the profiled NLL (bounded Brent over the other "
                "parameter); error = half the 68.27% interval"
            ),
            "iminuit_MIGRAD_MINOS": (
                "Minuit, errordef=0.5, tol=1e-6, strategy 2, limits = box: MIGRAD estimate, "
                "HESSE error, MINOS intervals at each level"
            ),
        }.get(method, "")

    # ------------------------------------------------------------------
    # torchregress: batched over replications
    # ------------------------------------------------------------------

    def _fit_torchregress(
        self,
        score: ScoreFn,
        design: LikelihoodDesign,
        x: Tensor,
        seed: int,
        *,
        n_candidates: int,
        chunk_size: int,
    ) -> tuple[Fit, ScoreMaximum]:
        """MLE, profile intervals and the statistic of the truth for every row of ``x``."""
        n_rows, n_params = x.shape[0], len(design.params)
        bounds = torch.tensor(design.bounds, dtype=x.dtype, device=x.device)
        best: ScoreMaximum = maximize_score(
            score,
            x,
            bounds,
            n_candidates=n_candidates,
            chunk_size=chunk_size,
            generator=torch.Generator().manual_seed(seed),
        )
        lower = np.empty((n_rows, len(LEVELS), n_params))
        upper = np.empty_like(lower)
        at_bound = np.zeros(lower.shape, dtype=bool)
        for level_index, level in enumerate(LEVELS):
            threshold = wilks_threshold(level)
            for j in range(n_params):
                interval: ProfileInterval = profile_interval(
                    score, x, best.theta, best.score, j, threshold, bounds, chunk_size=chunk_size
                )
                lower[:, level_index, j] = interval.lower.cpu().numpy()
                upper[:, level_index, j] = interval.upper.cpu().numpy()
                at_bound[:, level_index, j] = (
                    (interval.lower_at_bound | interval.upper_at_bound).cpu().numpy()
                )
        truth = torch.tensor(design.truth, dtype=x.dtype, device=x.device).expand(n_rows, -1)
        lam_truth = likelihood_ratio_statistic(score, x, truth, best.score, chunk_size=chunk_size)
        fit = Fit(
            estimate=best.theta.cpu().numpy(),
            error=0.5 * (upper[:, 0] - lower[:, 0]),
            lower=lower,
            upper=upper,
            at_bound=at_bound,
            lam_truth=lam_truth.cpu().numpy(),
        )
        return fit, best

    @staticmethod
    def _joint_statistic_error(
        design: LikelihoodDesign, x: Tensor, best: ScoreMaximum, reference: Fit, fit: Fit
    ) -> float:
        """``likelihood_ratio_statistic`` vs the exact value on the joint region.

        Checked at the truth and on a per-row bank of 16 points on each exact
        ``JOINT_LEVELS`` ellipse around the closed-form mean, where the
        statistic equals the Wilks threshold with 2 dof.
        """
        angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # [K, 2]
        root = np.linalg.cholesky(_BIV_COV / design.n)
        radii = [math.sqrt(2.0 * _delta(LEVELS[level], df=2)) for level in JOINT_LEVELS]
        offsets = np.concatenate([r * circle @ root.T for r in radii])  # [2K, 2]
        bank = torch.as_tensor(
            reference.estimate[:, None, :] + offsets[None], dtype=x.dtype, device=x.device
        )
        statistic = likelihood_ratio_statistic(design.score, x, bank, best.score, clamp=False)
        expected = np.repeat([0.5 * r**2 for r in radii], len(angles))
        on_ellipse = np.abs(statistic.cpu().numpy() - expected).max()
        at_truth = np.abs(fit.lam_truth - reference.lam_truth).max()
        return float(max(on_ellipse, at_truth))

    # ------------------------------------------------------------------
    # torchregress: learned per-observation scores
    # ------------------------------------------------------------------

    def _learned_score(
        self, method: str, design: LikelihoodDesign, config: HarnessConfig
    ) -> tuple[ScoreFn, float]:
        """Train ``p(x_i | theta)`` (flow) or its ratio (classifier) on prior simulations.

        Returns the data-set score ``(theta [M, P], x [M, n]) -> [M]`` (the sum
        of the per-observation score over the ``n`` i.i.d. observations) and
        the training time in seconds.
        """
        from torchregress.losses import (
            NeuralRatioLoss,
            NormalizingFlowLoss,
            build_ratio_classifier,
            create_flow_model,
        )

        assert design.simulate is not None
        simulate = design.simulate
        set_harness_seed(config.seed)
        generator = torch.Generator().manual_seed(int(config.seed) + 5)
        device = _device()
        n_params = len(design.params)
        box = torch.tensor(design.bounds, dtype=torch.float32)
        centre, half = box.mean(dim=1), 0.5 * (box[:, 1] - box[:, 0])

        def prior(*shape: int) -> Tensor:
            """Uniform draws on the box, in the network's coordinates ``[-1, 1]^P``."""
            return 2.0 * torch.rand(*shape, n_params, generator=generator) - 1.0

        pilot = simulate(centre + half * prior(4096), generator)
        x_loc, x_scale = pilot.mean(dim=0), pilot.std(dim=0)
        steps, batch = LEARNED_BUDGET_SMOKE if config.smoke else LEARNED_BUDGET

        model: torch.nn.Module
        if method == "tr_FlowScore":
            flow = create_flow_model(
                n_features=pilot.shape[1],
                context_dim=n_params,
                flow_type="maf",
                n_transforms=1,
                hidden_features=LEARNED_HIDDEN,
                activation=torch.nn.SiLU,  # smooth in theta: Newton needs Hessians
            )
            model = NormalizingFlowLoss(flow=flow, reduction="mean").to(device)
            point_score = flow_score(model)
        else:
            classifier = build_ratio_classifier(
                context_dim=n_params, observable_dim=pilot.shape[1], hidden_dims=LEARNED_HIDDEN
            )
            model = NeuralRatioLoss(classifier, criterion="bce", reduction="mean").to(device)
            point_score = ratio_classifier_score(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNED_LR)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

        t0 = perf_counter()
        for _ in range(steps):
            u = prior(batch)
            z = ((simulate(centre + half * u, generator) - x_loc) / x_scale).to(device)
            if method == "tr_FlowScore":
                loss = model(u.to(device), z)
            else:
                negatives = prior(batch, LEARNED_NEGATIVES).to(device)
                loss = model(u.to(device), z, negative_context=negatives)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
        train_s = perf_counter() - t0

        model.eval().double().requires_grad_(False)
        centre, half = centre.double().to(device), half.double().to(device)
        x_loc, x_scale = x_loc.double().to(device), x_scale.double().to(device)

        def score(theta: Tensor, x: Tensor) -> Tensor:
            rows, n_obs = x.shape
            u = ((theta - centre) / half).repeat_interleave(n_obs, dim=0)
            z = ((x.reshape(-1, 1) - x_loc) / x_scale).to(theta.dtype)
            return point_score(u, z).view(rows, n_obs).sum(dim=1)

        return score, train_s

    # ------------------------------------------------------------------
    # External comparators: one replication at a time
    # ------------------------------------------------------------------

    @staticmethod
    def _fit_reference(design: LikelihoodDesign, data: np.ndarray) -> Fit:
        estimate, error, lower, upper = design.closed_form(data)
        lam = design.nll(np.asarray(design.truth), data) - design.nll(estimate, data)
        return Fit(estimate, error, lower, upper, np.zeros(lower.shape, dtype=bool), np.array(lam))

    @staticmethod
    def _fit_scipy(design: LikelihoodDesign, data: np.ndarray) -> Fit:
        from scipy.optimize import Bounds, minimize, minimize_scalar

        box = np.asarray(design.bounds)
        n_params = len(box)
        if n_params > 2:
            raise NotImplementedError("scipy profile supports at most two parameters")

        result = minimize(
            lambda theta: design.nll(theta, data),
            box.mean(axis=1),
            method="trust-constr",
            bounds=Bounds(box[:, 0], box[:, 1]),
            options={"gtol": 1e-10, "xtol": 1e-12, "maxiter": 2000},
        )
        if not result.success:
            raise RuntimeError(f"scipy trust-constr failed: {result.message}")
        estimate, f_min = np.asarray(result.x, dtype=float), float(result.fun)

        def profile(j: int, t: float) -> float:
            if n_params == 1:
                return design.nll(np.array([t]), data)
            other = 1 - j
            theta = np.empty(2)
            theta[j] = t

            def inner(v: float) -> float:
                theta[other] = v
                return design.nll(theta, data)

            return float(
                minimize_scalar(
                    inner, bounds=tuple(box[other]), method="bounded", options={"xatol": 1e-11}
                ).fun
            )

        lower = np.empty((len(LEVELS), n_params))
        upper = np.empty_like(lower)
        at_bound = np.zeros(lower.shape, dtype=bool)
        for level_index, level in enumerate(LEVELS):
            delta = _delta(level)
            for j in range(n_params):

                def gap(t: float, j: int = j, delta: float = delta) -> float:
                    return profile(j, t) - f_min - delta

                for side, (out, edge) in enumerate(((lower, box[j, 0]), (upper, box[j, 1]))):
                    if gap(edge) <= 0.0:
                        out[level_index, j] = edge
                        at_bound[level_index, j] = True
                    else:
                        a, b = (edge, estimate[j]) if side == 0 else (estimate[j], edge)
                        out[level_index, j] = brentq(gap, a, b, xtol=1e-13, rtol=1e-14)
        lam = design.nll(np.asarray(design.truth), data) - f_min
        return Fit(estimate, 0.5 * (upper[0] - lower[0]), lower, upper, at_bound, np.array(lam))

    @staticmethod
    def _fit_iminuit(design: LikelihoodDesign, data: np.ndarray) -> Fit:
        from iminuit import Minuit

        names = design.params
        box = np.asarray(design.bounds)

        def cost(*theta: float) -> float:
            return design.nll(np.asarray(theta, dtype=float), data)

        minuit = Minuit(cost, *box.mean(axis=1).tolist(), name=names)
        minuit.errordef = Minuit.LIKELIHOOD  # 0.5: cost is a negative log-likelihood
        minuit.limits = [tuple(row) for row in box.tolist()]
        minuit.tol = 1e-6  # EDM goal = 0.002 * tol * errordef
        minuit.strategy = 2
        minuit.migrad()
        minuit.hesse()
        if not minuit.valid:
            raise RuntimeError(f"MIGRAD minimum is not valid (edm={minuit.fmin.edm:.3g})")
        estimate = np.array([minuit.values[p] for p in names])
        error = np.array([minuit.errors[p] for p in names])
        f_min = float(minuit.fval)
        lower = np.empty((len(LEVELS), len(names)))
        upper = np.empty_like(lower)
        at_bound = np.zeros(lower.shape, dtype=bool)
        for level_index, level in enumerate(LEVELS):
            minuit.minos(cl=level)
            for j, p in enumerate(names):
                merror = minuit.merrors[p]
                on_limit = bool(merror.at_lower_limit or merror.at_upper_limit)
                if not merror.is_valid and not on_limit:
                    raise RuntimeError(f"MINOS failed for {p} at cl={level}: {merror}")
                lower[level_index, j] = (
                    box[j, 0] if merror.at_lower_limit else estimate[j] + merror.lower
                )
                upper[level_index, j] = (
                    box[j, 1] if merror.at_upper_limit else estimate[j] + merror.upper
                )
                at_bound[level_index, j] = on_limit
        lam = cost(*design.truth) - f_min
        return Fit(estimate, error, lower, upper, at_bound, np.array(lam))

    # ------------------------------------------------------------------
    # Monte Carlo run
    # ------------------------------------------------------------------

    def _run_method(
        self, method: str, design: LikelihoodDesign, config: HarnessConfig
    ) -> dict[str, Any]:
        """Metrics of one method on one design (raises on failure)."""
        learned = method in _LEARNED
        if learned:
            n_rep = N_REPLICATIONS_LEARNED_SMOKE if config.smoke else N_REPLICATIONS_LEARNED
        else:
            n_rep = N_REPLICATIONS_SMOKE if config.smoke else N_REPLICATIONS
        data = [
            design.draw(np.random.default_rng(config.seed * 100_003 + rep), design.n, design.truth)
            for rep in range(n_rep)
        ]
        reference = _stack([self._fit_reference(design, d) for d in data])
        extras: dict[str, float] = {}
        joint_thresholds: tuple[float, ...] | None = None
        if design.joint:
            joint_thresholds = tuple(_delta(LEVELS[level], df=2) for level in JOINT_LEVELS)

        if method.startswith("tr_"):
            x = torch.as_tensor(np.stack(data), dtype=torch.float64, device=_device())
            if learned:
                score, extras["amortized_train_s"] = self._learned_score(method, design, config)
                options = {
                    "n_candidates": LEARNED_CANDIDATES,
                    "chunk_size": _chunk_size(x, _CHUNK_ELEMENTS_LEARNED),
                }
            else:
                score = design.score
                options = {"n_candidates": 256, "chunk_size": _chunk_size(x, _CHUNK_ELEMENTS)}
            t0 = perf_counter()
            fit, best = self._fit_torchregress(score, design, x, config.seed, **options)
            elapsed = perf_counter() - t0
            if design.joint:
                joint_thresholds = tuple(
                    wilks_threshold(LEVELS[level], df=2) for level in JOINT_LEVELS
                )
                if not learned:
                    extras["JointStatDiffVsReference"] = self._joint_statistic_error(
                        design, x, best, reference, fit
                    )
                    extras["WilksThresholdErr"] = wilks_threshold_error()
        else:
            fit_one = {
                "closed_form_reference": self._fit_reference,
                "scipy_optimize": self._fit_scipy,
                "iminuit_MIGRAD_MINOS": self._fit_iminuit,
            }[method]
            t0 = perf_counter()
            fit = _stack([fit_one(design, d) for d in data])
            elapsed = perf_counter() - t0

        return {
            **summarize(fit, design.truth, reference, joint_thresholds),
            **extras,
            "Parameters": ",".join(f"{p}={v:g}" for p, v in zip(design.params, design.truth)),
            "Replications": n_rep,
            "train_s": elapsed / n_rep,
            "eval_s": 0.0,
            "Notes": self.method_notes(method),
        }

    def run(
        self,
        dataset_name: str = "",
        config: HarnessConfig | None = None,
        splits: dict[str, np.ndarray] | None = None,
        *,
        scenario_name: str | None = None,
    ) -> list[dict[str, Any]]:
        del splits, scenario_name
        cfg = config or HarnessConfig()
        design = DESIGNS.get(dataset_name)
        rows: list[dict[str, Any]] = []
        for method in self.methods():
            base = {
                "Method": f"{self.name}/{method}",
                "Library": self.library_name(method),
                "LibraryVersion": self.library_version(method),
                "Dataset": dataset_name,
                "Suite": self.name,
                "SourceURL": "",
                "SyntheticFallback": False,  # synthetic by design: known truth
                "Device": str(_device()) if method.startswith("tr_") else "cpu",
            }
            if design is None:
                rows.append({**base, "Notes": f"failed: unknown design {dataset_name!r}"})
                continue
            if method in _LEARNED and design.simulate is None:
                rows.append(
                    {**base, "Notes": "skipped: learned-score rows run on lik_gaussian_mu_sigma"}
                )
                continue
            try:
                rows.append({**base, **self._run_method(method, design, cfg)})
            except Exception as exc:  # noqa: BLE001 — one method failing must not drop the rest
                rows.append({**base, "Notes": f"failed: {type(exc).__name__}: {exc}"})
        return rows

    # HarnessRunner abstract surface (unused: custom run drives everything).
    def fit(self, method: str, splits: dict[str, np.ndarray], config: HarnessConfig) -> Any:
        raise NotImplementedError("likelihood_inference uses custom run()")

    def predict(
        self, method: str, model_state: Any, X_test: np.ndarray, config: HarnessConfig
    ) -> dict[str, np.ndarray]:
        raise NotImplementedError("likelihood_inference uses custom run()")

    def evaluate(
        self,
        method: str,
        predictions: dict[str, np.ndarray],
        y_test: np.ndarray,
        config: HarnessConfig,
    ) -> dict[str, float]:
        raise NotImplementedError("likelihood_inference uses custom run()")


__all__ = ["LikelihoodInferenceSuite"]

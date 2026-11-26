"""Marginal posteriors among many nuisances: marginal ratio vs joint ratio vs density estimation.

Question: when two parameters of interest sit among ``P - 2`` nuisance
parameters, how do the routes to their marginal posterior ``p(theta_I | x)``
compare as ``P`` grows?

* **Marginal ratio** (``tr_MarginalRatioEstimator``):
  ``torchregress.inference.MarginalRatioEstimator`` with the single marginal
  ``(0, 1)`` (CNRE, ``K`` = half the batch in-batch negatives).  The nuisances
  are integrated out by the simulator: the classifier never sees them.  The
  posterior is a ``RatioPosterior`` built by ``joint.as_joint``.
* **Joint ratio** (``tr_JointRatio``): one ratio over all ``P`` parameters,
  assembled from the primitives (``build_ratio_classifier`` on the same
  embedding, ``NeuralRatioLoss(criterion="cnre")``, negatives from
  ``in_batch_negative_index``), its ``RatioPosterior`` over ``P`` parameters on
  a bank of full prior draws, and the interest columns of its
  sampling-importance-resampled draws (``.marginal(interest)``: draws only, no
  density).
* **Density estimation**: ``tr_JointRegressor`` (amortised marginal posterior,
  ``x -> theta_I``) and ``tr_JointRegressor_full`` (``x -> theta``, then
  ``.marginal(interest)``), skipped above ``P = 16``: there the default
  estimator drops the flow head and its Gaussian head carries
  ``P (P + 3) / 2`` outputs for a posterior whose nuisance block is close to
  the prior (4 observations, ``P - 2`` nuisances).
* **External** (import-gated, ``failed: ModuleNotFoundError`` when absent):
  ``sbi_NPE`` (sbi NPE, NSF, on ``theta_I``) and ``sbi_NRE_C`` (sbi NRE-C on
  ``theta_I``, its trained classifier wrapped in the same ``RatioPosterior`` as
  the torchregress ratio rows).
* ``oracle_exact`` (reference): the exact marginal posterior.

Designs (seeded, exact reference; registered as datasets of this suite):

* ``mr_linear_p{4,16,64,256}`` -- the simulator of the library test
  (``tests/inference/test_marginal_ratio.py``): ``theta ~ N(0, I_P)``,
  ``x = A theta + 0.5 eps`` with ``D = 4`` observations; the interest loadings
  are fixed and the nuisance loadings scaled by ``1 / sqrt(P - 2)`` (the
  nuisance noise in ``x`` has the same size for every ``P``).  Exact
  ``N(mu_I, Sigma_II)``.
* ``mr_nonlinear_p16`` -- ``x = A_I h(theta_I) + A_N theta_N + 0.5 eps`` with
  ``h = (theta_1^2, theta_2, theta_1 theta_2)``: a curved, bimodal posterior
  in ``theta_1``.  Given ``theta_I`` the nuisances enter linearly and are
  integrated out exactly, ``x | theta_I ~ N(A_I h, A_N A_N^T + 0.25 I)``, so
  the exact marginal posterior is a 2-D quadrature on a 201 x 201 grid over
  ``[-5, 5]^2`` (density exact up to the quadrature of its normaliser; draws
  uniform within grid cells).

Budget (every trained row): 50 000 simulations, batch 256, at most 200 epochs,
patience 20, Adam(W) lr 1e-3, embedding / hidden widths (64, 64) (smoke: 2 000
simulations, 3 epochs).  Fresh simulations: 1 000 test and 1 000 calibration
observations (smoke 150 / 150); ratio posteriors use a bank of 16 384 prior
draws (smoke 4 096) and 200 draws per observation (smoke 100).

Metrics per row (test observations; the exact posterior of each is known):
``MeanErr`` (mean |posterior mean error| in exact posterior sd), ``SdRatio``
(mean predicted / exact posterior sd) and ``SdLogErr`` (mean |log ratio|);
``NLL`` and ``NLLGapToOracle`` (paired SE) of the true ``theta_I`` where a
density exists; ``EnergyDist`` (energy distance to exact posterior draws, both
sets whitened by the exact posterior covariance); ``HPD_KS`` / ``HPD_KS_p``
(``hpd_calibration``, density rows) and ``SBC_minP`` (smallest per-parameter
``sbc_uniformity_pvalue`` of the SBC ranks, 10 bins); for ratio rows
``NormZMedian`` / ``NormZ_q05`` / ``NormZ_q95`` (``RatioPosterior.normalisation``)
and ``ESSMedian`` / ``ESSMin``; the 90% conformal region of the default score
(``JointConformal`` calibrated on fresh simulations): ``Coverage90`` and
``LogVolume90``; ``train_s``, ``PosteriorTime_s`` (evaluation seconds per
observation), ``NParams``; ``P``, ``NSim``.

Caveats: the conformal region of a draws-only row (``tr_JointRatio``, and
density rows without one) uses the sample-ball score; ``EnergyDist`` has a
positive Monte Carlo floor from finite draws (the oracle row shows it); SIR
draws repeat bank points, so a ratio row's draws are worth its ESS.
"""

from __future__ import annotations

import copy
import importlib.metadata as md
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torchregress.inference import MarginalRatioEstimator, RatioPosterior
from torchregress.joint import (
    GaussianJoint,
    HPDScore,
    JointConformal,
    JointPredictive,
    JointRegressor,
    LatentScore,
    SampleBallScore,
    as_joint,
    hpd_calibration,
)
from torchregress.losses import NeuralRatioLoss, build_ratio_classifier, in_batch_negative_index
from torchregress.losses.nre import neural_ratio_logits
from torchregress.metrics import sbc_uniformity_pvalue, simulation_based_calibration_ranks

from harness.core import set_harness_seed
from harness.runners import HarnessConfig, HarnessRunner

D_OBS = 4
SIGMA = 0.5
INTEREST = (0, 1)
P_FULL_MAX = 16
GRID_N = 201
GRID_HALF = 5.0
_SOURCE = "synthetic simulators in suites/tabular/marginal_ratio.py"
METHODS_ENV = "TORCHREGRESS_MARGINAL_RATIO_METHODS"


@dataclass(frozen=True)
class RatioDesign:
    name: str
    kind: str  # "linear" | "nonlinear"
    p: int


DESIGNS: dict[str, RatioDesign] = {
    **{f"mr_linear_p{p}": RatioDesign(f"mr_linear_p{p}", "linear", p) for p in (4, 16, 64, 256)},
    "mr_nonlinear_p16": RatioDesign("mr_nonlinear_p16", "nonlinear", 16),
}


@dataclass(frozen=True)
class Budget:
    n_sim: int
    n_test: int
    n_cal: int
    n_bank: int
    n_draws: int
    max_epochs: int
    patience: int
    batch_size: int = 256
    lr: float = 1e-3
    hidden: tuple[int, ...] = (64, 64)
    embedding_dim: int = 32


def budget_for(cfg: HarnessConfig) -> Budget:
    if cfg.smoke:
        return Budget(2000, 150, 150, 4096, 100, min(max(int(cfg.epochs), 1), 3), 2)
    return Budget(50_000, 1000, 1000, 16_384, 200, 200, 20)


# ------------------------------------------------------------------ simulators
def _loadings(design: RatioDesign) -> tuple[Tensor, Tensor]:
    """Interest loadings ``[D, 2]`` (linear) or ``[D, 3]`` (nonlinear) and nuisance ``[D, P-2]``."""
    g = torch.Generator().manual_seed(1)
    if design.kind == "linear":
        a_i = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.7, -0.5], [0.3, 0.6]])
    else:
        a_i = torch.tensor([[0.6, 0.0, 0.3], [0.0, 1.0, 0.0], [0.4, -0.5, 0.5], [-0.3, 0.6, 0.4]])
    a_n = torch.randn(D_OBS, design.p - 2, generator=g) / math.sqrt(design.p - 2)
    return a_i.double(), a_n.double()


def _features(design: RatioDesign, theta_i: Tensor) -> Tensor:
    if design.kind == "linear":
        return theta_i
    t1, t2 = theta_i[..., 0], theta_i[..., 1]
    return torch.stack([t1.square(), t2, t1 * t2], dim=-1)


def simulate(design: RatioDesign, n: int, seed: int) -> tuple[Tensor, Tensor]:
    """``theta [n, P]`` (float64) and ``x [n, D]``."""
    g = torch.Generator().manual_seed(seed)
    theta = torch.randn(n, design.p, generator=g, dtype=torch.float64)
    a_i, a_n = _loadings(design)
    x = _features(design, theta[:, :2]) @ a_i.T + theta[:, 2:] @ a_n.T
    return theta, x + SIGMA * torch.randn(n, D_OBS, generator=g, dtype=torch.float64)


def _std_normal_log_prob(theta: Tensor) -> Tensor:
    return -0.5 * theta.square().sum(-1) - 0.5 * theta.shape[-1] * math.log(2 * math.pi)


class _GridPosterior(JointPredictive):
    """Exact 2-D marginal posterior of the nonlinear design, by quadrature on a grid."""

    has_density = True

    def __init__(self, design: RatioDesign, x: Tensor) -> None:
        self.design = design
        self.x = x.double()
        a_i, a_n = _loadings(design)
        self._a_i = a_i
        cov = a_n @ a_n.T + SIGMA**2 * torch.eye(D_OBS, dtype=torch.float64)
        self._lik = torch.distributions.MultivariateNormal(
            torch.zeros(D_OBS, dtype=torch.float64), cov
        )
        axis = torch.linspace(-GRID_HALF, GRID_HALF, GRID_N, dtype=torch.float64)
        self.h = float(axis[1] - axis[0])
        self.grid = torch.cartesian_prod(axis, axis)  # [G, 2]
        log_u = torch.cat(
            [
                self._unnormalised(self.grid.expand(len(rows), -1, -1), self.x[rows])
                for rows in torch.arange(len(x)).split(64)
            ]
        )  # [n, G]
        self.log_z = torch.logsumexp(log_u, dim=1) + 2 * math.log(self.h)
        self._w = torch.softmax(log_u, dim=1)

    def _unnormalised(self, theta: Tensor, x: Tensor) -> Tensor:
        """``log p(x | theta_I) + log p(theta_I)``, ``theta [n, S, 2]``, ``x [n, D]`` -> ``[n, S]``."""
        mean = _features(self.design, theta) @ self._a_i.T
        return self._lik.log_prob(x.unsqueeze(1) - mean) + _std_normal_log_prob(theta)

    @property
    def batch_size(self) -> int:
        return int(self.x.shape[0])

    @property
    def event_dim(self) -> int:
        return 2

    @property
    def dtype(self) -> torch.dtype:
        return torch.float64

    @property
    def device(self) -> torch.device:
        return self.x.device

    def log_prob(self, y: Tensor, mask: Tensor | None = None) -> Tensor:
        y = self._check(y).double()
        y3 = y if y.dim() == 3 else y.unsqueeze(1)
        out = self._unnormalised(y3, self.x) - self.log_z.unsqueeze(1)
        return out if y.dim() == 3 else out[:, 0]

    def sample(self, n_samples: int) -> Tensor:
        idx = torch.multinomial(self._w, n_samples, replacement=True)
        jitter = (torch.rand(self.batch_size, n_samples, 2, dtype=torch.float64) - 0.5) * self.h
        return self.grid[idx] + jitter

    def mean(self, n_samples: int = 512) -> Tensor:
        return self._w @ self.grid

    def covariance(self, n_samples: int = 512) -> Tensor:
        m = self.mean()
        second = torch.einsum("ng,gi,gj->nij", self._w, self.grid, self.grid)
        return (
            second
            - m.unsqueeze(-1) * m.unsqueeze(-2)
            + (self.h**2 / 12) * torch.eye(2, dtype=torch.float64)
        )


def oracle_posterior(design: RatioDesign, x: Tensor) -> JointPredictive:
    if design.kind == "nonlinear":
        return _GridPosterior(design, x)
    a_i, a_n = _loadings(design)
    a = torch.cat([a_i, a_n], dim=1)
    cov = torch.linalg.inv(torch.eye(design.p, dtype=torch.float64) + a.T @ a / SIGMA**2)
    mean = x.double() @ (cov @ a.T / SIGMA**2).T
    idx = list(INTEREST)
    chol = torch.linalg.cholesky(cov[idx][:, idx])
    return GaussianJoint(mean[:, idx], chol)


# --------------------------------------------------------------------- rows
@dataclass
class _Fitted:
    make: Callable[[Tensor], JointPredictive]  # observations [n, D] -> predictive of theta_I
    n_params: int = 0
    info: dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    ratio: Callable[[JointPredictive], RatioPosterior | None] | None = None


def _prior_bank(m: int, d: int, seed: int) -> Tensor:
    return torch.randn(m, d, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def _fit_marginal_ratio(
    design: RatioDesign, data: dict[str, Tensor], b: Budget, seed: int
) -> _Fitted:
    est = MarginalRatioEstimator(
        design.p,
        [INTEREST],
        observation_dim=D_OBS,
        embedding_dim=b.embedding_dim,
        embedding_hidden=b.hidden,
        head_hidden=b.hidden,
    ).double()
    est.fit(
        data["theta"],
        data["x"],
        max_epochs=b.max_epochs,
        patience=b.patience,
        batch_size=b.batch_size,
        lr=b.lr,
        seed=seed,
    )
    bank = _prior_bank(b.n_bank, 2, seed + 101)

    def make(x: Tensor) -> JointPredictive:
        with torch.no_grad():
            post = as_joint(
                est,
                x,
                prior_samples=bank,
                marginal=INTEREST,
                prior_log_prob=_std_normal_log_prob,
                min_ess=0,
            )
        if not isinstance(post, RatioPosterior):
            raise TypeError(f"as_joint(MarginalRatioEstimator) gave {type(post).__name__}")
        return post

    result = est.training_result_
    return _Fitted(
        make,
        n_params=sum(p.numel() for p in est.parameters()),
        info={"Epochs": len(result.history), "BestEpoch": result.best_epoch},
        notes="MarginalRatioEstimator(P, [(0, 1)]) (CNRE, K = batch / 2), RatioPosterior via as_joint",
        ratio=lambda pred: pred if isinstance(pred, RatioPosterior) else None,
    )


class _JointRatioNet(nn.Module):
    """Embedding of ``x`` plus one CNRE ratio classifier over all ``P`` parameters."""

    def __init__(self, p: int, b: Budget) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = D_OBS
        for h in b.hidden:
            layers += [nn.Linear(width, h), nn.SiLU()]
            width = h
        self.embed = nn.Sequential(*layers, nn.Linear(width, b.embedding_dim))
        self.loss = NeuralRatioLoss(
            build_ratio_classifier(p, b.embedding_dim, hidden_dims=b.hidden),
            criterion="cnre",
            gamma=1.0,
        )

    def log_ratio(self, theta: Tensor, x: Tensor, chunk: int = 1 << 22) -> Tensor:
        """``theta [n, S, P]`` and ``x [n, D]`` -> ``[n, S]``."""
        emb = self.embed(x)
        n, s, p = theta.shape
        rows = max(1, chunk // max(1, s * (p + emb.shape[1])))
        parts = []
        for start in range(0, n, rows):
            th = theta[start : start + rows]
            e = emb[start : start + rows].unsqueeze(1).expand(-1, s, -1)
            logits = neural_ratio_logits(
                self.loss.classifier, th.reshape(-1, p), e.reshape(-1, e.shape[-1])
            )
            parts.append(logits.reshape(th.shape[0], s))
        return torch.cat(parts)


def _fit_joint_ratio(design: RatioDesign, data: dict[str, Tensor], b: Budget, seed: int) -> _Fitted:
    torch.manual_seed(seed)
    net = _JointRatioNet(design.p, b).double()
    theta, x = data["theta"], data["x"]
    x_loc, x_scale = x.mean(0), x.std(0)
    xs = (x - x_loc) / x_scale
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(x), generator=gen)
    n_val = max(2, round(0.1 * len(x)))
    val, tr = perm[:n_val], perm[n_val:]

    def batch_loss(rows: Tensor, generator: torch.Generator) -> Tensor:
        th = theta[rows]
        neg = in_batch_negative_index(len(rows), max(1, len(rows) // 2), generator=generator)
        return net.loss(th, net.embed(xs[rows]), negative_context=th[neg])

    opt = torch.optim.AdamW(net.parameters(), lr=b.lr)
    best, best_state, wait, epochs = math.inf, copy.deepcopy(net.state_dict()), 0, 0
    for epoch in range(b.max_epochs):
        net.train()
        order = tr[torch.randperm(len(tr), generator=gen)]
        for start in range(0, len(order), b.batch_size):
            rows = order[start : start + b.batch_size]
            if len(rows) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            batch_loss(rows, gen).backward()
            opt.step()
        net.eval()
        val_gen = torch.Generator().manual_seed(seed + 1)
        with torch.no_grad():
            parts = [
                batch_loss(r, val_gen) * len(r) for r in val.split(b.batch_size) if len(r) >= 2
            ]
            current = float(torch.stack(parts).sum() / len(val))
        epochs = epoch + 1
        if current < best - 1e-6:
            best, best_state, wait = current, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
            if wait >= b.patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    bank = _prior_bank(b.n_bank, design.p, seed + 101)

    def log_ratio(th: Tensor, obs: Tensor) -> Tensor:
        return net.log_ratio(th, (obs - x_loc) / x_scale)

    def full(x_new: Tensor) -> RatioPosterior:
        with torch.no_grad():
            return RatioPosterior(
                log_ratio, x_new, bank, prior_log_prob=_std_normal_log_prob, min_ess=0
            )

    def make(x_new: Tensor) -> JointPredictive:
        return full(x_new).marginal(list(INTEREST))

    return _Fitted(
        make,
        n_params=sum(p.numel() for p in net.parameters()),
        info={"Epochs": epochs},
        notes=(
            f"one CNRE ratio over all P = {design.p} parameters (build_ratio_classifier + "
            "NeuralRatioLoss, in_batch_negative_index negatives, same embedding and widths); "
            "RatioPosterior on full prior draws, interest columns of its SIR draws (no density)"
        ),
        ratio=lambda pred: getattr(pred, "base", None),
    )


def _fit_regressor(
    design: RatioDesign, data: dict[str, Tensor], b: Budget, seed: int, full: bool
) -> _Fitted:
    target = data["theta"] if full else data["theta"][:, list(INTEREST)]
    model = JointRegressor(
        hidden=b.hidden,
        max_epochs=b.max_epochs,
        patience=b.patience,
        batch_size=b.batch_size,
        lr=b.lr,
        device="cpu",
        seed=seed,
    ).fit(data["x"].float().numpy(), target.float().numpy())

    def make(x: Tensor) -> JointPredictive:
        with torch.no_grad():
            pred = model.predict(x.float().numpy())
            return pred.marginal(list(INTEREST)) if full else pred

    n_params = sum(p.numel() for h in getattr(model, "_heads", {}).values() for p in h.parameters())
    what = f"x -> all P = {design.p} parameters, then .marginal((0, 1))" if full else "x -> theta_I"
    return _Fitted(
        make,
        n_params=n_params,
        info={
            "Members": list(model.members_),
            "StackingWeights": [round(float(w), 4) for w in model.weights_],
        },
        notes=f"JointRegressor (auto, hidden {b.hidden}), {what}",
    )


def _sbi_prior() -> Any:
    return torch.distributions.MultivariateNormal(torch.zeros(2), torch.eye(2))


class _SbiPosterior(JointPredictive):
    """Per-observation sbi posterior (NPE) as a ``JointPredictive`` (one sbi call per row)."""

    has_density = True

    def __init__(self, posterior: Any, x: Tensor) -> None:
        self.posterior = posterior
        self.x = x.float()

    @property
    def batch_size(self) -> int:
        return int(self.x.shape[0])

    @property
    def event_dim(self) -> int:
        return 2

    @property
    def dtype(self) -> torch.dtype:
        return torch.float32

    @property
    def device(self) -> torch.device:
        return self.x.device

    def sample(self, n_samples: int) -> Tensor:
        rows = [
            self.posterior.sample((n_samples,), x=xi, show_progress_bars=False) for xi in self.x
        ]
        return torch.stack(rows).double()

    def log_prob(self, y: Tensor, mask: Tensor | None = None) -> Tensor:
        y = self._check(y).float()
        y3 = y if y.dim() == 3 else y.unsqueeze(1)
        out = torch.stack(
            [self.posterior.log_prob(yi, x=xi) for yi, xi in zip(y3, self.x, strict=True)]
        )
        out = out.double()
        return out if y.dim() == 3 else out[:, 0]


def _fit_sbi(method: str, data: dict[str, Tensor], b: Budget, seed: int) -> _Fitted:
    from sbi.inference import NPE, NRE_C

    theta_i = data["theta"][:, list(INTEREST)].float()
    x = data["x"].float()
    torch.manual_seed(seed)
    train_kw = {
        "training_batch_size": b.batch_size,
        "learning_rate": b.lr,
        "max_num_epochs": b.max_epochs,
        "stop_after_epochs": b.patience,
        "show_train_summary": False,
    }
    if method == "sbi_NPE":
        inf = NPE(prior=_sbi_prior(), density_estimator="nsf", show_progress_bars=False)
        net = inf.append_simulations(theta_i, x).train(**train_kw)
        posterior = inf.build_posterior()

        def make(x_new: Tensor) -> JointPredictive:
            return _SbiPosterior(posterior, x_new)

        return _Fitted(
            make,
            n_params=sum(p.numel() for p in net.parameters()),
            notes="sbi NPE (NSF, defaults) on theta_I; one sbi sample / log_prob call per observation",
        )
    inf = NRE_C(prior=_sbi_prior(), show_progress_bars=False)
    net = inf.append_simulations(theta_i, x).train(**train_kw)
    net.eval()
    bank = _prior_bank(b.n_bank, 2, seed + 101)

    def log_ratio(th: Tensor, obs: Tensor) -> Tensor:
        n, s, _ = th.shape
        flat = th.reshape(-1, 2).float()
        xs = obs.float().unsqueeze(1).expand(-1, s, -1).reshape(-1, obs.shape[-1])
        with torch.no_grad():
            return net(flat, xs).reshape(n, s).double()

    def make(x_new: Tensor) -> JointPredictive:
        return RatioPosterior(
            log_ratio, x_new, bank, prior_log_prob=_std_normal_log_prob, min_ess=0
        )

    return _Fitted(
        make,
        n_params=sum(p.numel() for p in net.parameters()),
        notes="sbi NRE-C (defaults) on theta_I; its classifier logit wrapped in the same RatioPosterior",
        ratio=lambda pred: pred if isinstance(pred, RatioPosterior) else None,
    )


# ------------------------------------------------------------------ metrics
def _energy_distance(a: Tensor, b: Tensor, whiten: Tensor) -> Tensor:
    """Per-row energy distance between draws ``a``, ``b`` ``[n, S, 2]`` after whitening ``[n, 2, 2]``."""
    aw = torch.linalg.solve_triangular(whiten, a.mT, upper=False).mT
    bw = torch.linalg.solve_triangular(whiten, b.mT, upper=False).mT
    ab = torch.cdist(aw, bw).mean((1, 2))
    aa = torch.cdist(aw, aw).mean((1, 2))
    bb = torch.cdist(bw, bw).mean((1, 2))
    return 2 * ab - aa - bb


def _default_score(pred: JointPredictive) -> tuple[str, Any]:
    if pred.has_latent:
        return "Latent", LatentScore()
    if pred.has_density:
        return "HPD", HPDScore(128)
    return "SampleBall", SampleBallScore(64)


def posterior_metrics(
    fitted: _Fitted,
    pred: JointPredictive,
    oracle: JointPredictive,
    truth: Tensor,
    pred_cal: JointPredictive,
    truth_cal: Tensor,
    oracle_lp: Tensor | None,
    n_draws: int,
    seed: int,
) -> dict[str, Any]:
    """Everything a row reports on the test observations (the exact posterior of each is known)."""
    out: dict[str, Any] = {"HasDensity": bool(pred.has_density)}
    truth, truth_cal = truth.to(pred.dtype), truth_cal.to(pred_cal.dtype)
    torch.manual_seed(seed + 7)
    with torch.no_grad():
        draws = pred.sample(n_draws).double()
        ref = oracle.sample(n_draws).double()
        m_ref, c_ref = oracle.mean().double(), oracle.covariance().double()
        c_ref = c_ref.expand(truth.shape[0], 2, 2)
        sd_ref = c_ref.diagonal(dim1=-2, dim2=-1).sqrt()
        m, sd = draws.mean(1), draws.std(1)
        out["MeanErr"] = float(((m - m_ref).abs() / sd_ref).mean())
        out["SdRatio"] = float((sd / sd_ref).mean())
        out["SdLogErr"] = float((sd / sd_ref).log().abs().mean())
        out["EnergyDist"] = float(_energy_distance(draws, ref, torch.linalg.cholesky(c_ref)).mean())
        ranks = simulation_based_calibration_ranks(draws, truth.double())
        sbc = sbc_uniformity_pvalue(ranks, n_bins=10, n_posterior_samples=n_draws)
        out["SBC_minP"] = float(torch.as_tensor(sbc["p_values"]).min())
        if pred.has_density:
            lp = pred.log_prob(truth).double()
            finite = torch.isfinite(lp)
            out["NLL"] = float(-lp[finite].mean())
            out["NLLSE"] = float(lp[finite].std() / math.sqrt(int(finite.sum())))
            out["NLLNonFiniteFrac"] = float(1 - finite.double().mean())
            if oracle_lp is not None:
                diff = (oracle_lp.to(lp) - lp)[finite]
                out["NLLGapToOracle"] = float(diff.mean())
                out["NLLGapSE"] = float(diff.std() / math.sqrt(diff.numel()))
            hpd = hpd_calibration(pred.hpd_level(truth, n_samples=256))
            out["HPD_KS"] = float(hpd.ks_statistic)
            out["HPD_KS_p"] = float(hpd.p_value)
        else:
            out["NLL"] = out["HPD_KS"] = out["HPD_KS_p"] = None
        ratio = fitted.ratio(pred) if fitted.ratio is not None else None
        if ratio is not None:
            z, ess = ratio.normalisation().double(), ratio.effective_sample_size().double()
            q = torch.quantile(z, torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64))
            out.update(
                {
                    "NormZ_q05": float(q[0]),
                    "NormZMedian": float(q[1]),
                    "NormZ_q95": float(q[2]),
                    "ESSMedian": float(ess.median()),
                    "ESSMin": float(ess.min()),
                }
            )
        name, score = _default_score(pred)
        region = JointConformal(score, 0.1).calibrate(pred_cal, truth_cal).region(pred)
        out["RegionScore"] = name
        out["Coverage90"] = float(region.contains(truth).double().mean())
        est, _ = region.log_volume(256)
        finite = torch.isfinite(est)
        out["LogVolume90"] = float(est[finite].mean()) if bool(finite.any()) else None
    return out


# -------------------------------------------------------------------- suite
_LIBRARY = {"oracle_exact": "reference", "sbi_NPE": "sbi", "sbi_NRE_C": "sbi"}
_METHODS = (
    "oracle_exact",
    "tr_MarginalRatioEstimator",
    "tr_JointRatio",
    "tr_JointRegressor",
    "tr_JointRegressor_full",
    "sbi_NPE",
    "sbi_NRE_C",
)


def methods_for(dataset: str) -> list[str]:
    wanted = {m.strip() for m in os.environ.get(METHODS_ENV, "").split(",") if m.strip()}
    return [m for m in _METHODS if not wanted or m in wanted]


class MarginalRatioSuite(HarnessRunner):
    """Marginal posterior of 2 parameters among P - 2 nuisances: ratio routes vs density estimation."""

    @property
    def name(self) -> str:
        return "marginal_ratio"

    @property
    def description(self) -> str:
        return (
            "Marginal posteriors among nuisances: marginal ratio (MarginalRatioEstimator) vs joint "
            "ratio vs JointRegressor density estimation vs sbi, against the exact posterior, P = 4..256"
        )

    @property
    def supported_datasets(self) -> list[str]:
        return list(DESIGNS)

    def methods(self) -> list[str]:
        return list(_METHODS)

    def library_name(self, method: str) -> str:
        return _LIBRARY.get(method, "torchregress")

    def library_version(self, method: str) -> str:
        lib = self.library_name(method)
        if lib == "reference":
            return ""
        try:
            return md.version(lib)
        except md.PackageNotFoundError:
            return ""

    def method_notes(self, method: str) -> str:
        return {
            "oracle_exact": "exact marginal posterior (closed form, or 2-D quadrature for the nonlinear design)",
            "tr_MarginalRatioEstimator": "marginal CNRE on (0, 1)",
            "tr_JointRatio": "joint CNRE over all P, interest columns of SIR draws",
            "tr_JointRegressor": "JointRegressor x -> theta_I",
            "tr_JointRegressor_full": "JointRegressor x -> theta, marginal",
            "sbi_NPE": "sbi NPE on theta_I",
            "sbi_NRE_C": "sbi NRE-C on theta_I",
        }[method]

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
        failed = {"NLL": None, "MeanErr": None, "train_s": None}
        if design is None:
            return [
                {
                    "Method": f"{self.name}/{m}",
                    "Library": self.library_name(m),
                    "Dataset": dataset_name,
                    "Suite": self.name,
                    **failed,
                    "Notes": f"failed: ValueError: unknown dataset {dataset_name!r}",
                }
                for m in methods_for(dataset_name)
            ]
        b = budget_for(cfg)
        seed = int(cfg.seed)
        theta, x = simulate(design, b.n_sim, 1000 * seed + 1)
        theta_te, x_te = simulate(design, b.n_test, 1000 * seed + 2)
        theta_ca, x_ca = simulate(design, b.n_cal, 1000 * seed + 3)
        data = {"theta": theta, "x": x}
        truth, truth_cal = theta_te[:, list(INTEREST)], theta_ca[:, list(INTEREST)]
        t0 = perf_counter()
        oracle_te, oracle_ca = oracle_posterior(design, x_te), oracle_posterior(design, x_ca)
        oracle_s = perf_counter() - t0
        with torch.no_grad():
            oracle_lp = oracle_te.log_prob(truth).double()
        rows: list[dict[str, Any]] = []
        for method in methods_for(dataset_name):
            set_harness_seed(cfg.seed)
            base = {
                "Method": f"{self.name}/{method}",
                "Library": self.library_name(method),
                "LibraryVersion": self.library_version(method),
                "Dataset": dataset_name,
                "Suite": self.name,
                "SourceURL": _SOURCE,
                "SyntheticFallback": False,
                "Device": "cpu",
                "P": design.p,
                "NSim": b.n_sim,
                "NTest": b.n_test,
                "NCal": b.n_cal,
                "NDraws": b.n_draws,
            }
            try:
                if method == "tr_JointRegressor_full" and design.p > P_FULL_MAX:
                    rows.append(
                        {
                            **base,
                            **failed,
                            "Notes": (
                                f"skipped: P = {design.p} > {P_FULL_MAX}: the default estimator drops "
                                "its flow head and the Gaussian head needs P (P + 3) / 2 outputs for "
                                "a nuisance block close to the prior"
                            ),
                        }
                    )
                    continue
                t1 = perf_counter()
                if method == "oracle_exact":
                    fitted = _Fitted(
                        lambda xx: oracle_posterior(design, xx), notes=self.method_notes(method)
                    )
                    train_s = 0.0
                elif method == "tr_MarginalRatioEstimator":
                    fitted = _fit_marginal_ratio(design, data, b, seed)
                elif method == "tr_JointRatio":
                    fitted = _fit_joint_ratio(design, data, b, seed)
                elif method in ("tr_JointRegressor", "tr_JointRegressor_full"):
                    fitted = _fit_regressor(design, data, b, seed, full=method.endswith("_full"))
                else:
                    fitted = _fit_sbi(method, data, b, seed)
                train_s = perf_counter() - t1 if method != "oracle_exact" else 0.0
                t2 = perf_counter()
                if method == "oracle_exact":
                    pred, pred_cal = oracle_te, oracle_ca
                else:
                    pred, pred_cal = fitted.make(x_te), fitted.make(x_ca)
                metrics = posterior_metrics(
                    fitted, pred, oracle_te, truth, pred_cal, truth_cal, oracle_lp, b.n_draws, seed
                )
                eval_s = perf_counter() - t2 + (oracle_s if method == "oracle_exact" else 0.0)
                rows.append(
                    {
                        **base,
                        **metrics,
                        **fitted.info,
                        "NParams": fitted.n_params,
                        "train_s": train_s,
                        "eval_s": eval_s,
                        "PosteriorTime_s": eval_s / (b.n_test + b.n_cal),
                        "Notes": fitted.notes,
                    }
                )
            except Exception as exc:  # noqa: BLE001 — one method failing must not drop the rest
                rows.append(
                    {**base, **failed, "Notes": f"failed: {type(exc).__name__}: {exc}"[:400]}
                )
        return rows

    # HarnessRunner abstract surface (unused: custom run drives everything).
    def fit(self, method: str, splits: dict[str, np.ndarray], config: HarnessConfig) -> Any:
        raise NotImplementedError("marginal_ratio uses custom run()")

    def predict(
        self, method: str, model_state: Any, X_test: np.ndarray, config: HarnessConfig
    ) -> dict[str, np.ndarray]:
        raise NotImplementedError("marginal_ratio uses custom run()")

    def evaluate(
        self,
        method: str,
        predictions: dict[str, np.ndarray],
        y_test: np.ndarray,
        config: HarnessConfig,
    ) -> dict[str, float]:
        raise NotImplementedError("marginal_ratio uses custom run()")

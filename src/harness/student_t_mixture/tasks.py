"""Conditional density tasks for the Student-t mixture head comparison.

Synthetic tasks draw ``x ~ U(-2, 2)^4`` and ``y | x`` from a known conditional
law, so every test row has an exact oracle log density (``oracle_logp``). They
probe one departure from a single Gaussian each:

* ``heavy_t`` (P=2): correlated multivariate Student-t, ``df = 3``;
* ``skewed`` (P=2): log-normal-skewed first output, second output correlated
  with it through the same latent;
* ``bimodal`` (P=2): two Gaussian modes with an ``x``-dependent weight;
* ``heteroscedastic`` (P=2): Gaussian, scale varying ~10x and correlation
  ``0.8 tanh(x0)`` with ``x`` (a single full Gaussian is the true family);
* ``correlated`` (P=5): Gaussian factor model (rank-2 + diagonal covariance);
* ``rare_tail`` (P=3): "metal-poor tail". ~1.5 % of rows (``x``-dependent
  prevalence, 0.02-8.6 %) come from a tail population whose third label
  ("[Fe/H]") is shifted by ``-1 - Exp(0.5)`` and observed with 2.5x larger
  label noise, and whose second label ("log g") is shifted by -0.6. Label noise
  is part of the target (training and test labels are equally noisy), so the
  oracle is the noisy-label conditional density. The ``rare`` subset (true
  membership, not selected on the outcome) measures tail calibration.

Real tasks are OpenML MULAN sets already registered in the harness
(``mt_scm20d``: 16 targets, ``mt_jura``: 3 skewed heavy-metal concentrations),
standardised per target on the training split; they have no oracle.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import special, stats

_LOG_2PI = math.log(2.0 * math.pi)
X_DIM = 4
RARE_INTERCEPT = -5.3599021118657015  # mean of expit(a + 1.5 x0), x0 ~ U(-2, 2), is 0.015
RARE_SLOPE = 1.5


# ---------------------------------------------------------------------------
# batched reference densities (float64)
# ---------------------------------------------------------------------------


def mvn_logpdf(y: np.ndarray, mu: np.ndarray, chol: np.ndarray) -> np.ndarray:
    """Row-wise ``log N(y | mu, L L^T)`` for ``y, mu [N, P]``, ``chol [N, P, P]`` (lower)."""
    r = np.linalg.solve(chol, (y - mu)[..., None])[..., 0]
    p = y.shape[-1]
    logdet = np.log(np.abs(np.diagonal(chol, axis1=-2, axis2=-1))).sum(-1)
    return -0.5 * (r**2).sum(-1) - logdet - 0.5 * p * _LOG_2PI


def mvt_logpdf(y: np.ndarray, mu: np.ndarray, chol: np.ndarray, df: float) -> np.ndarray:
    """Row-wise multivariate Student-t log density with scale ``L L^T``."""
    if math.isinf(df):
        return mvn_logpdf(y, mu, chol)
    r = np.linalg.solve(chol, (y - mu)[..., None])[..., 0]
    p = y.shape[-1]
    q = (r**2).sum(-1)
    logdet = np.log(np.abs(np.diagonal(chol, axis1=-2, axis2=-1))).sum(-1)
    return (
        special.gammaln((df + p) / 2)
        - special.gammaln(df / 2)
        - 0.5 * p * math.log(df * math.pi)
        - logdet
        - 0.5 * (df + p) * np.log1p(q / df)
    )


def _chol2(s1: np.ndarray, s2: np.ndarray, rho: np.ndarray | float) -> np.ndarray:
    """Cholesky factors ``[N, 2, 2]`` of ``[[s1^2, rho s1 s2], [., s2^2]]``."""
    n = len(s1)
    rho = np.broadcast_to(np.asarray(rho, dtype=np.float64), (n,))
    out = np.zeros((n, 2, 2))
    out[:, 0, 0] = s1
    out[:, 1, 0] = rho * s2
    out[:, 1, 1] = np.sqrt(1.0 - rho**2) * s2
    return out


def _norm_logpdf(y: np.ndarray, mu: np.ndarray | float, sd: np.ndarray | float) -> np.ndarray:
    return stats.norm.logpdf(y, loc=mu, scale=sd)


# ---------------------------------------------------------------------------
# task containers
# ---------------------------------------------------------------------------


@dataclass
class TaskData:
    """One seeded draw of a task (targets in the units metrics are reported in)."""

    name: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    oracle_logp: np.ndarray | None = None
    subsets: dict[str, np.ndarray] = field(default_factory=dict)
    tail_coord: int | None = None
    tail_oracle: Any = None  # TailOracle for tasks with a rare tail
    synthetic: bool = True
    source_url: str = ""
    notes: str = ""

    @property
    def n_targets(self) -> int:
        return int(self.y_train.shape[1])


@dataclass(frozen=True)
class Task:
    """A named task: ``make(seed, n_train, n_test) -> TaskData``."""

    name: str
    n_targets: int
    family: str
    description: str
    make: Callable[[int, int, int], TaskData]
    synthetic: bool = True


def _x(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.uniform(-2.0, 2.0, size=(n, X_DIM))


def _seed(task: str, seed: int) -> np.random.Generator:
    tag = sum(ord(c) * 31**i for i, c in enumerate(task)) % (2**31)
    return np.random.default_rng([seed, tag])


# --- heavy_t ---------------------------------------------------------------

HEAVY_DF = 3.0


def _heavy_params(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.stack(
        [np.sin(1.5 * x[:, 0]) + 0.5 * x[:, 1], 0.5 * x[:, 0] * x[:, 1] + 0.3 * x[:, 2]], -1
    )
    s1 = 0.3 * (1 + 0.3 * np.tanh(x[:, 2]))
    s2 = 0.3 * (1 + 0.3 * np.tanh(x[:, 3]))
    return mu, _chol2(s1, s2, 0.5)


def sample_heavy_t(
    x: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    n = len(x)
    mu, chol = _heavy_params(x)
    g = rng.chisquare(HEAVY_DF, size=n) / HEAVY_DF
    return mu + np.einsum("npq,nq->np", chol, rng.normal(size=(n, 2))) / np.sqrt(g)[:, None], {}


def heavy_t_logpdf(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    mu, chol = _heavy_params(x)
    return mvt_logpdf(y, mu, chol, HEAVY_DF)


# --- skewed ----------------------------------------------------------------

SKEW_A = 0.7
SKEW_RHO = 0.6
_SKEW_M = math.exp(SKEW_A**2 / 2)
_SKEW_SD = math.sqrt((math.exp(SKEW_A**2) - 1) * math.exp(SKEW_A**2))


def _skew_params(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    mu = np.stack([0.8 * np.tanh(x[:, 0]) + 0.4 * x[:, 1], np.cos(x[:, 1]) - 0.3 * x[:, 2]], -1)
    s1 = 0.4 * (1 + 0.4 * special.expit(x[:, 2]))
    return mu, s1, np.full(len(x), 0.3), SKEW_RHO


def sample_skewed(
    x: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    n = len(x)
    mu, s1, s2, rho = _skew_params(x)
    z1, z2 = rng.normal(size=n), rng.normal(size=n)
    y1 = mu[:, 0] + s1 * (np.exp(SKEW_A * z1) - _SKEW_M) / _SKEW_SD
    y2 = mu[:, 1] + s2 * (rho * z1 + math.sqrt(1 - rho**2) * z2)
    return np.stack([y1, y2], -1), {}


def skewed_logpdf(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    mu, s1, s2, rho = _skew_params(x)
    arg = (y[:, 0] - mu[:, 0]) * _SKEW_SD / s1 + _SKEW_M
    with np.errstate(divide="ignore", invalid="ignore"):
        z1 = np.log(arg) / SKEW_A
        jac = np.log(s1 * SKEW_A / _SKEW_SD) + SKEW_A * z1
        out = (
            _norm_logpdf(z1, 0.0, 1.0)
            - jac
            + _norm_logpdf(y[:, 1], mu[:, 1] + s2 * rho * z1, s2 * math.sqrt(1 - rho**2))
        )
    return np.where(arg > 0, out, -np.inf)


# --- bimodal ---------------------------------------------------------------

BIMODAL_SD = 0.25


def _bimodal_params(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = special.expit(2.0 * x[:, 0])
    mu = np.stack([0.5 * x[:, 1], np.sin(x[:, 2])], -1)
    delta = np.stack([1.0 + 0.3 * x[:, 1], np.full(len(x), 0.6)], -1)
    return w, mu, delta


def sample_bimodal(
    x: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    n = len(x)
    w, mu, delta = _bimodal_params(x)
    sign = np.where(rng.random(n) < w, 1.0, -1.0)
    chol = _chol2(np.full(n, BIMODAL_SD), np.full(n, BIMODAL_SD), 0.3)
    return mu + sign[:, None] * delta + np.einsum("npq,nq->np", chol, rng.normal(size=(n, 2))), {}


def bimodal_logpdf(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    w, mu, delta = _bimodal_params(x)
    chol = _chol2(np.full(len(x), BIMODAL_SD), np.full(len(x), BIMODAL_SD), 0.3)
    return np.logaddexp(
        np.log(w) + mvn_logpdf(y, mu + delta, chol),
        np.log1p(-w) + mvn_logpdf(y, mu - delta, chol),
    )


# --- heteroscedastic -------------------------------------------------------


def _hetero_params(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.stack([x[:, 0] + 0.5 * np.sin(2 * x[:, 1]), 0.5 * x[:, 0] - 0.25 * x[:, 3] ** 2], -1)
    s1 = 0.05 + 0.6 * special.expit(2.0 * x[:, 1])
    s2 = 0.05 + 0.6 * special.expit(-2.0 * x[:, 1] + x[:, 2])
    return mu, _chol2(s1, s2, 0.8 * np.tanh(x[:, 0]))


def sample_heteroscedastic(
    x: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    mu, chol = _hetero_params(x)
    return mu + np.einsum("npq,nq->np", chol, rng.normal(size=(len(x), 2))), {}


def heteroscedastic_logpdf(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    mu, chol = _hetero_params(x)
    return mvn_logpdf(y, mu, chol)


# --- correlated ------------------------------------------------------------

_CORR = np.random.default_rng(12345)
CORR_W = _CORR.normal(size=(5, 3))
CORR_V = _CORR.normal(scale=0.7, size=(3, X_DIM))
CORR_B = _CORR.normal(size=(5, 2))
CORR_NOISE = 0.1


def _corr_params(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.tanh(x @ CORR_V.T) @ CORR_W.T
    base = CORR_B @ CORR_B.T + CORR_NOISE**2 * np.eye(5)
    c = 0.5 * (1 + 0.5 * special.expit(x[:, 2]))
    chol = c[:, None, None] * np.linalg.cholesky(base)[None]
    return mu, chol


def sample_correlated(
    x: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    mu, chol = _corr_params(x)
    return mu + np.einsum("npq,nq->np", chol, rng.normal(size=(len(x), 5))), {}


def correlated_logpdf(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    mu, chol = _corr_params(x)
    return mvn_logpdf(y, mu, chol)


# --- rare_tail -------------------------------------------------------------

RARE_LABEL_NOISE = (0.05, 0.1, 0.25)  # labels 1-2, label 3 main, label 3 tail
RARE_INTRINSIC = (0.3, 0.2)  # labels 1-2 scatter, label 3 main scatter
RARE_SHIFT = -1.0
RARE_EXP_SCALE = 0.5
RARE_LOGG_SHIFT = -0.6


def rare_prevalence(x: np.ndarray) -> np.ndarray:
    return special.expit(RARE_INTERCEPT + RARE_SLOPE * x[:, 0])


def _rare_params(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu12 = np.stack([np.sin(x[:, 0]) + 0.3 * x[:, 1], 0.5 * x[:, 1] - 0.2 * x[:, 0] ** 2], -1)
    mu3 = 0.3 * np.tanh(x[:, 2]) + 0.2 * x[:, 3] - 0.1
    s12 = math.hypot(RARE_INTRINSIC[0], RARE_LABEL_NOISE[0])
    chol = _chol2(np.full(len(x), s12), np.full(len(x), s12), 0.6)
    return mu12, mu3, chol


def sample_rare_tail(
    x: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    n = len(x)
    mu12, mu3, chol = _rare_params(x)
    rare = rng.random(n) < rare_prevalence(x)
    y12 = mu12 + np.einsum("npq,nq->np", chol, rng.normal(size=(n, 2)))
    y12[rare, 1] += RARE_LOGG_SHIFT
    main3 = mu3 + rng.normal(scale=math.hypot(RARE_INTRINSIC[1], RARE_LABEL_NOISE[1]), size=n)
    tail3 = (
        mu3
        + RARE_SHIFT
        - rng.exponential(RARE_EXP_SCALE, size=n)
        + rng.normal(scale=RARE_LABEL_NOISE[2], size=n)
    )
    return np.column_stack([y12, np.where(rare, tail3, main3)]), {"rare": rare, "main": ~rare}


def rare_tail_logpdf(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    mu12, mu3, chol = _rare_params(x)
    pi = rare_prevalence(x)
    main = mvn_logpdf(y[:, :2], mu12, chol) + _norm_logpdf(
        y[:, 2], mu3, math.hypot(RARE_INTRINSIC[1], RARE_LABEL_NOISE[1])
    )
    shift = np.array([0.0, RARE_LOGG_SHIFT])
    # -(y3) = -(mu3 + shift) + Exp(scale) + N(0, s): exponentially modified Gaussian.
    s = RARE_LABEL_NOISE[2]
    tail3 = stats.exponnorm.logpdf(-y[:, 2], RARE_EXP_SCALE / s, loc=-(mu3 + RARE_SHIFT), scale=s)
    tail = mvn_logpdf(y[:, :2], mu12 + shift, chol) + tail3
    return np.logaddexp(np.log1p(-pi) + main, np.log(pi) + tail)


#: Absolute "[Fe/H]" threshold of the rare-tail candidate selection (``y3 < -1.2``).
RARE_THRESHOLD = -1.2


def rare_tail_y3_cdf(x: np.ndarray, y3: np.ndarray) -> np.ndarray:
    """Oracle marginal CDF of the tail label ``y3 | x`` (it does not depend on ``y1, y2``)."""
    _, mu3, _ = _rare_params(x)
    pi = rare_prevalence(x)
    main = stats.norm.cdf(y3, mu3, math.hypot(RARE_INTRINSIC[1], RARE_LABEL_NOISE[1]))
    s = RARE_LABEL_NOISE[2]
    # P(y3 <= t) = P(-y3 >= -t), -y3 exponnorm-distributed.
    tail = stats.exponnorm.sf(-y3, RARE_EXP_SCALE / s, loc=-(mu3 + RARE_SHIFT), scale=s)
    return (1.0 - pi) * main + pi * tail


def oracle_quantile(
    cdf: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x: np.ndarray,
    q: float,
    lo: float = -20.0,
    hi: float = 20.0,
) -> np.ndarray:
    """Row-wise quantile of a monotone oracle CDF by bisection (60 halvings)."""
    a, b = np.full(len(x), lo), np.full(len(x), hi)
    for _ in range(60):
        mid = 0.5 * (a + b)
        below = cdf(x, mid) < q
        a, b = np.where(below, mid, a), np.where(below, b, mid)
    return 0.5 * (a + b)


@dataclass(frozen=True)
class TailOracle:
    """Oracle marginal CDF of the tail coordinate and the selection threshold."""

    cdf: Callable[[np.ndarray, np.ndarray], np.ndarray]
    threshold: float


TAIL_ORACLES: dict[str, TailOracle] = {"rare_tail": TailOracle(rare_tail_y3_cdf, RARE_THRESHOLD)}


# --- generic synthetic driver ----------------------------------------------

Sampler = Callable[[np.ndarray, np.random.Generator], tuple[np.ndarray, dict[str, np.ndarray]]]
LogPdf = Callable[[np.ndarray, np.ndarray], np.ndarray]

#: name -> (sampler of y | x, oracle log density, tail coordinate)
SYNTHETIC: dict[str, tuple[Sampler, LogPdf, int | None]] = {
    "heavy_t": (sample_heavy_t, heavy_t_logpdf, None),
    "skewed": (sample_skewed, skewed_logpdf, None),
    "bimodal": (sample_bimodal, bimodal_logpdf, None),
    "heteroscedastic": (sample_heteroscedastic, heteroscedastic_logpdf, None),
    "correlated": (sample_correlated, correlated_logpdf, None),
    "rare_tail": (sample_rare_tail, rare_tail_logpdf, 2),
}


def make_synthetic(name: str) -> Callable[[int, int, int], TaskData]:
    sampler, logpdf, tail = SYNTHETIC[name]

    def make(seed: int, n_train: int, n_test: int) -> TaskData:
        rng = _seed(name, seed)
        x = _x(rng, n_train + n_test)
        y, subsets = sampler(x, rng)
        notes = ""
        if "rare" in subsets:
            notes = f"rare fraction {subsets['rare'].mean():.4f} (train {subsets['rare'][:n_train].sum()} rows)"
        return TaskData(
            name,
            x[:n_train].astype(np.float32),
            y[:n_train],
            x[n_train:].astype(np.float32),
            y[n_train:],
            oracle_logp=logpdf(x[n_train:], y[n_train:]),
            subsets={k: v[n_train:] for k, v in subsets.items()},
            tail_coord=tail,
            tail_oracle=TAIL_ORACLES.get(name),
            notes=notes,
        )

    return make


# --- real ------------------------------------------------------------------


def make_real(name: str) -> Callable[[int, int, int], TaskData]:
    def make(seed: int, n_train: int, n_test: int) -> TaskData:
        from harness.datasets import load_dataset

        splits = load_dataset(name, seed=42 + seed)
        y_tr = np.asarray(splits["y_train"], dtype=np.float64)
        y_te = np.asarray(splits["y_test"], dtype=np.float64)
        m, s = y_tr.mean(0), y_tr.std(0)
        s = np.where(s > 0, s, 1.0)
        return TaskData(
            name,
            np.asarray(splits["X_train"], dtype=np.float32),
            (y_tr - m) / s,
            np.asarray(splits["X_test"], dtype=np.float32),
            (y_te - m) / s,
            synthetic=False,
            source_url=str(splits.get("_source_url", "")),
            notes="targets standardised on the training split; metrics in standardised units",
        )

    return make


TASKS: dict[str, Task] = {
    t.name: t
    for t in (
        Task(
            "heavy_t",
            2,
            "heavy tails",
            "bivariate Student-t df=3, rho=0.5",
            make_synthetic("heavy_t"),
        ),
        Task(
            "skewed",
            2,
            "skew",
            "log-normal-skewed y1, y2 correlated via the same latent",
            make_synthetic("skewed"),
        ),
        Task(
            "bimodal",
            2,
            "multimodal",
            "two Gaussian modes, x-dependent weight",
            make_synthetic("bimodal"),
        ),
        Task(
            "heteroscedastic",
            2,
            "Gaussian (true family)",
            "Gaussian, 10x scale range, rho(x) = 0.8 tanh(x0)",
            make_synthetic("heteroscedastic"),
        ),
        Task(
            "correlated",
            5,
            "Gaussian, full covariance",
            "rank-2 + diagonal factor model",
            make_synthetic("correlated"),
        ),
        Task(
            "rare_tail",
            3,
            "rare tail + label noise",
            "1.5% tail population: [Fe/H]-like label shifted by -1 - Exp(0.5), 2.5x label noise",
            make_synthetic("rare_tail"),
        ),
        Task(
            "mt_scm20d",
            16,
            "real",
            "OpenML MULAN scm20d (16 targets)",
            make_real("mt_scm20d"),
            False,
        ),
        Task("mt_jura", 3, "real", "OpenML MULAN jura (Cd, Co, Cu)", make_real("mt_jura"), False),
    )
}

#: Training / test rows per task (full mode). Real tasks use their own split.
SIZES: dict[str, tuple[int, int]] = {
    "heavy_t": (8000, 10000),
    "skewed": (8000, 10000),
    "bimodal": (8000, 10000),
    "heteroscedastic": (8000, 10000),
    "correlated": (8000, 10000),
    "rare_tail": (16000, 40000),
}
SMOKE_SIZES: dict[str, tuple[int, int]] = {k: (1500, 2000) for k in SIZES} | {
    "rare_tail": (3000, 6000)
}


def load_task(name: str, seed: int, *, smoke: bool = False) -> TaskData:
    n_train, n_test = (SMOKE_SIZES if smoke else SIZES).get(name, (0, 0))
    return TASKS[name].make(seed, n_train, n_test)

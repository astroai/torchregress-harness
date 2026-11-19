"""Exact parity of :class:`torchregress.losses.StudentTMixture` against external software.

Every case builds a random mixture (float64 unless stated), evaluates one
operation with torchregress and with an independent reference, and records the
maximum absolute, relative and *scaled* error (``|a - b| / max(1, |b|)``, or an
operation-specific scale documented on the case). A case passes when its error
is below the case tolerance; the suite fails if any case fails.

References:

* ``scipy.stats.multivariate_t`` / ``multivariate_normal`` (log densities, masked
  marginals, linear observations, conditioning through the (P+1)-variate joint);
* ``scipy.stats.t`` / ``norm`` (marginal CDFs, quantiles via ``brentq`` on the
  log-CDF, censored log-CDFs);
* ``torch.distributions.MixtureSameFamily`` of ``MultivariateNormal`` (``df = inf``)
  and of ``Independent(StudentT)`` (diagonal scales, finite ``df``);
* an independent NumPy reconstruction of the ``MixtureDensityLoss`` output layout.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
from scipy import optimize, special, stats
from torchregress.losses import MixtureDensityLoss, StudentTMixture

FORMS: tuple[str, ...] = ("scale_tril", "precision_tril", "scale_diag")

#: Tolerances on the scaled error of each operation (float64 unless noted).
TOL: dict[str, float] = {
    "log_prob": 1e-10,
    "log_prob_large_df": 1e-8,  # scipy's own gammaln difference cancels at df >= 1e6
    "log_prob_torch_dist": 1e-11,
    "masked_log_prob": 1e-10,
    "observation_log_prob": 1e-9,
    "censored_log_prob": 1e-10,
    "condition_log_prob": 1e-9,
    "condition_unchanged": 4.5e-16,  # log_softmax re-normalisation of the weights: <= 2 ulp
    "log_prob_mpmath": 1e-10,
    "marginal_cdf": 1e-12,
    "marginal_cdf_lower_tail_rel": 1e-9,
    "marginal_quantile": 1e-10,
    "mdn_layout": 1e-10,
    "moments": 1e-11,
    "float32_log_prob": 2e-5,
    "gaussian_limit": 100.0,  # bound on |error| x df (O(1/df) convergence)
    "gradcheck": 0.0,
    "sample_ks": 0.0,
}


@dataclass
class ParityCase:
    """One parity comparison."""

    case: str
    op: str
    reference: str
    form: str = ""
    df: float = math.inf
    n_components: int = 0
    n_dim: int = 0
    n_evals: int = 0
    max_abs_err: float = 0.0
    max_rel_err: float = 0.0
    max_scaled_err: float = 0.0
    tol: float = 0.0
    passed: bool = True
    seconds: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> dict[str, Any]:
        row = asdict(self)
        for key in ("df", "max_abs_err", "max_rel_err", "max_scaled_err", "tol"):
            row[key] = _jsonable(row[key])
        return row


def _jsonable(v: float) -> float | str:
    if isinstance(v, float) and not math.isfinite(v):
        return "inf" if v > 0 else ("-inf" if v < 0 else "nan")
    return float(v)


def _errors(got: np.ndarray, ref: np.ndarray) -> tuple[float, float, float, int]:
    """``(max abs, max rel, max scaled, n)`` over finite references; non-finite must agree."""
    got = np.asarray(got, dtype=np.float64).ravel()
    ref = np.asarray(ref, dtype=np.float64).ravel()
    nonfinite = ~np.isfinite(ref)
    if np.any(nonfinite):
        same = (got[nonfinite] == ref[nonfinite]) | (
            np.isnan(got[nonfinite]) & np.isnan(ref[nonfinite])
        )
        if not bool(np.all(same)):
            return math.inf, math.inf, math.inf, int(ref.size)
    fin = ~nonfinite
    if not np.any(fin):
        return 0.0, 0.0, 0.0, int(ref.size)
    diff = np.abs(got[fin] - ref[fin])
    if not np.all(np.isfinite(diff)):
        return math.inf, math.inf, math.inf, int(ref.size)
    absref = np.abs(ref[fin])
    big = absref >= 1e-8  # relative error only where it is meaningful
    rel = diff[big] / absref[big] if np.any(big) else np.zeros(1)
    scaled = diff / np.maximum(1.0, absref)
    return float(diff.max()), float(rel.max()), float(scaled.max()), int(ref.size)


def _mp_log_t(x: np.ndarray, loc: np.ndarray, sigma: np.ndarray, df: float) -> float:
    """log t_df(x | loc, sigma) with the Gamma ratio and log1p in 50-digit mpmath."""
    import mpmath

    with mpmath.workdps(50):
        p = len(x)
        r = mpmath.matrix((x - loc).tolist())
        s = mpmath.matrix(sigma.tolist())
        q = (r.T * mpmath.lu_solve(s, r))[0]
        nu = mpmath.mpf(df)
        val = (
            mpmath.loggamma((nu + p) / 2)
            - mpmath.loggamma(nu / 2)
            - mpmath.mpf(p) / 2 * mpmath.log(nu * mpmath.pi)
            - mpmath.log(mpmath.det(s)) / 2
            - (nu + p) / 2 * mpmath.log1p(q / nu)
        )
        return float(val)


def _finish(case: ParityCase, got: np.ndarray, ref: np.ndarray, start: float) -> ParityCase:
    case.max_abs_err, case.max_rel_err, case.max_scaled_err, case.n_evals = _errors(got, ref)
    case.passed = case.max_scaled_err <= case.tol
    case.seconds = time.perf_counter() - start
    return case


# ---------------------------------------------------------------------------
# random mixtures
# ---------------------------------------------------------------------------


@dataclass
class _Mix:
    logits: np.ndarray  # [B, K]
    loc: np.ndarray  # [B, K, P]
    factor: np.ndarray  # [B, K, P, P] or [B, K, P]
    sigma: np.ndarray  # [B, K, P, P] scale matrices
    form: str
    df: float

    @property
    def log_w(self) -> np.ndarray:
        return self.logits - special.logsumexp(self.logits, axis=-1, keepdims=True)

    def as_torch(self, dtype: torch.dtype = torch.float64) -> StudentTMixture:
        return build(
            torch.as_tensor(self.logits, dtype=dtype),
            torch.as_tensor(self.loc, dtype=dtype),
            self.form,
            torch.as_tensor(self.factor, dtype=dtype),
            self.df,
        )


def build(
    logits: torch.Tensor,
    loc: torch.Tensor,
    form: str,
    factor: torch.Tensor,
    df: float | torch.Tensor,
) -> StudentTMixture:
    """``StudentTMixture`` with ``factor`` passed as ``form`` (``scale_tril`` / ``precision_tril`` / ``scale_diag``)."""
    if form == "scale_tril":
        return StudentTMixture(logits, loc, scale_tril=factor, df=df)
    if form == "precision_tril":
        return StudentTMixture(logits, loc, precision_tril=factor, df=df)
    if form == "scale_diag":
        return StudentTMixture(logits, loc, scale_diag=factor, df=df)
    raise ValueError(form)


def _random_mix(
    rng: np.random.Generator,
    b: int,
    k: int,
    p: int,
    form: str,
    df: float,
    *,
    spread: float = 2.0,
    scale_range: tuple[float, float] = (0.3, 1.5),
) -> _Mix:
    logits = rng.normal(size=(b, k))
    loc = rng.normal(scale=spread, size=(b, k, p))
    diag = rng.uniform(*scale_range, size=(b, k, p))
    if form == "scale_diag":
        sigma = np.einsum("bkp,pq->bkpq", diag**2, np.eye(p))
        return _Mix(logits, loc, diag, sigma, form, df)
    tri = np.tril(rng.normal(scale=0.4, size=(b, k, p, p)), -1) + np.einsum(
        "bkp,pq->bkpq", diag, np.eye(p)
    )
    gram = tri @ np.swapaxes(tri, -1, -2)
    sigma = gram if form == "scale_tril" else np.linalg.inv(gram)
    sigma = 0.5 * (sigma + np.swapaxes(sigma, -1, -2))
    return _Mix(logits, loc, tri, sigma, form, df)


def _points(rng: np.random.Generator, mix: _Mix, far: bool = True) -> np.ndarray:
    """One point per row: near a random component, some rows 10x / 100x out in the tails."""
    b, k, p = mix.loc.shape
    comp = rng.integers(k, size=b)
    chol = np.linalg.cholesky(mix.sigma[np.arange(b), comp])
    z = rng.normal(size=(b, p))
    mult = np.ones(b)
    if far:
        mult[b // 2 :] = 10.0
        mult[3 * b // 4 :] = 100.0
    return mix.loc[np.arange(b), comp] + mult[:, None] * np.einsum("bpq,bq->bp", chol, z)


def _scipy_component(x: np.ndarray, loc: np.ndarray, sigma: np.ndarray, df: float) -> float:
    if math.isinf(df):
        return float(stats.multivariate_normal(mean=loc, cov=sigma).logpdf(x))
    return float(stats.multivariate_t(loc=loc, shape=sigma, df=df).logpdf(x))


def _scipy_components(mix: _Mix, x: np.ndarray) -> np.ndarray:
    b, k, _ = mix.loc.shape
    out = np.empty((b, k))
    for i in range(b):
        for j in range(k):
            out[i, j] = _scipy_component(x[i], mix.loc[i, j], mix.sigma[i, j], mix.df)
    return out


def _mixture(log_w: np.ndarray, comp: np.ndarray) -> np.ndarray:
    return special.logsumexp(log_w + comp, axis=-1)


# ---------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------


def case_log_prob(rng: np.random.Generator, form: str, df: float, k: int, p: int) -> ParityCase:
    start = time.perf_counter()
    big = df >= 1e6 and math.isfinite(df)
    c = ParityCase(
        f"log_prob/{form}/df={df:g}/K={k}/P={p}",
        "log_prob",
        "scipy.stats.multivariate_t" if math.isfinite(df) else "scipy.stats.multivariate_normal",
        form,
        df,
        k,
        p,
        tol=TOL["log_prob_large_df" if big else "log_prob"],
    )
    mix = _random_mix(rng, 48, k, p, form, df)
    x = _points(rng, mix)
    tm = mix.as_torch()
    got_c = tm.component_log_prob(torch.from_numpy(x)).numpy()
    got = tm.log_prob(torch.from_numpy(x)).numpy()
    ref_c = _scipy_components(mix, x)
    ref = _mixture(mix.log_w, ref_c)
    _finish(c, np.concatenate([got, got_c.ravel()]), np.concatenate([ref, ref_c.ravel()]), start)
    return c


def case_log_prob_mpmath(rng: np.random.Generator, form: str, df: float) -> ParityCase:
    """Large ``df`` against a 50-digit mpmath evaluation (scipy cancels there)."""
    start = time.perf_counter()
    mix = _random_mix(rng, 12, 1, 4, form, df)
    x = _points(rng, mix)
    got = mix.as_torch().log_prob(torch.from_numpy(x)).numpy()
    ref = np.array([_mp_log_t(x[i], mix.loc[i, 0], mix.sigma[i, 0], df) for i in range(len(x))])
    sp = np.array(
        [
            float(stats.multivariate_t(mix.loc[i, 0], mix.sigma[i, 0], df=df).logpdf(x[i]))
            for i in range(len(x))
        ]
    )
    c = ParityCase(
        f"log_prob_mpmath/{form}/df={df:g}",
        "log_prob_mpmath",
        "mpmath (50 digits)",
        form,
        df,
        1,
        4,
        tol=TOL["log_prob_mpmath"],
    )
    _finish(c, got, ref, start)
    c.extra["scipy_max_abs_err_vs_mpmath"] = float(np.abs(sp - ref).max())
    return c


def case_torch_distributions(
    rng: np.random.Generator, form: str, df: float, k: int, p: int
) -> ParityCase:
    """``df = inf`` (any form) or diagonal finite ``df`` against ``torch.distributions``."""
    start = time.perf_counter()
    mix = _random_mix(rng, 64, k, p, form, df)
    x = torch.from_numpy(_points(rng, mix))
    logits = torch.from_numpy(mix.logits)
    loc = torch.from_numpy(mix.loc)
    D = torch.distributions
    if form == "scale_diag" and math.isfinite(df) and p != 1:
        # Independent(StudentT) is a product of independent t's (one mixing variable per
        # coordinate); a multivariate t with diagonal scale shares one. Equal only at P = 1.
        raise ValueError("finite-df diagonal comparison is only exact at P = 1")
    if form == "scale_diag":
        scale = torch.from_numpy(mix.factor)
        base: D.Distribution = (
            D.Independent(D.Normal(loc, scale), 1)
            if math.isinf(df)
            else D.Independent(D.StudentT(torch.full_like(loc, df), loc, scale), 1)
        )
        ref_name = (
            "MixtureSameFamily(Independent(" + ("Normal" if math.isinf(df) else "StudentT") + "))"
        )
    else:
        if math.isfinite(df):
            raise ValueError("torch.distributions has no multivariate Student-t")
        base = (
            D.MultivariateNormal(loc, scale_tril=torch.from_numpy(mix.factor))
            if form == "scale_tril"
            else D.MultivariateNormal(
                loc, precision_matrix=torch.from_numpy(mix.factor @ np.swapaxes(mix.factor, -1, -2))
            )
        )
        ref_name = "MixtureSameFamily(MultivariateNormal)"
    ref = D.MixtureSameFamily(D.Categorical(logits=logits), base).log_prob(x).numpy()
    got = mix.as_torch().log_prob(x).numpy()
    c = ParityCase(
        f"torch_dist/{form}/df={df:g}/K={k}/P={p}",
        "log_prob_torch_dist",
        "torch.distributions." + ref_name,
        form,
        df,
        k,
        p,
        tol=TOL["log_prob_torch_dist"],
    )
    return _finish(c, got, ref, start)


def case_masked(rng: np.random.Generator, form: str, df: float, k: int, p: int) -> ParityCase:
    start = time.perf_counter()
    mix = _random_mix(rng, 48, k, p, form, df)
    x = _points(rng, mix)
    mask = rng.random(x.shape) < 0.6
    mask[0] = False
    mask[1] = True
    x_nan = np.where(mask, x, np.nan)
    tm = mix.as_torch()
    got = tm.log_prob(torch.from_numpy(x_nan), mask=torch.from_numpy(mask)).numpy()
    ref = np.empty(len(x))
    for i in range(len(x)):
        o = np.flatnonzero(mask[i])
        if o.size == 0:
            ref[i] = 0.0
            continue
        comp = [
            _scipy_component(x[i, o], mix.loc[i, j, o], mix.sigma[i, j][np.ix_(o, o)], df)
            for j in range(k)
        ]
        ref[i] = _mixture(mix.log_w[i], np.array(comp))
    c = ParityCase(
        f"masked/{form}/df={df:g}/K={k}/P={p}",
        "masked_log_prob",
        "scipy.stats.multivariate_t on the observed sub-vector",
        form,
        df,
        k,
        p,
        tol=TOL["masked_log_prob"],
    )
    return _finish(c, got, ref, start)


def case_observation(rng: np.random.Generator, form: str, df: float, n_obs: int) -> ParityCase:
    start = time.perf_counter()
    b, k, p = 32, 3, 4
    mix = _random_mix(rng, b, k, p, form, df)
    design = rng.normal(size=(b, k, n_obs, p)) / math.sqrt(p)
    offset = rng.normal(size=(b, k, n_obs))
    noise = rng.uniform(0.01, 0.5, size=(b, n_obs))
    valid = rng.random((b, n_obs)) < 0.75
    valid[0] = False
    valid[1] = True
    z = rng.normal(scale=2.0, size=(b, n_obs))
    tm = mix.as_torch()
    got = tm.component_observation_log_prob(
        torch.from_numpy(np.where(valid, z, np.nan)),
        torch.from_numpy(design),
        torch.from_numpy(noise),
        offset=torch.from_numpy(offset),
        valid=torch.from_numpy(valid),
    ).numpy()
    ref = np.zeros((b, k))
    for i in range(b):
        v = np.flatnonzero(valid[i])
        if v.size == 0:
            continue
        for j in range(k):
            a = design[i, j][v]
            mean = a @ mix.loc[i, j] + offset[i, j][v]
            cov = a @ mix.sigma[i, j] @ a.T + np.diag(noise[i, v])
            ref[i, j] = _scipy_component(z[i, v], mean, cov, df)
    c = ParityCase(
        f"observation/{form}/df={df:g}/D={n_obs}",
        "observation_log_prob",
        "scipy.stats.multivariate_t(A mu + b, A Sigma A^T + diag(n)) on valid entries",
        form,
        df,
        k,
        p,
        tol=TOL["observation_log_prob"],
        extra={"n_obs": n_obs, "branch": "direct" if n_obs <= p else "information"},
    )
    return _finish(c, got, ref, start)


def case_censored(rng: np.random.Generator, form: str, df: float) -> ParityCase:
    start = time.perf_counter()
    b, k, p, m = 32, 3, 3, 2
    mix = _random_mix(rng, b, k, p, form, df)
    design = rng.normal(size=(b, k, m, p))
    offset = rng.normal(size=(b, k, m))
    noise = rng.uniform(0.0, 0.3, size=(b, m))
    upper = rng.random((b, m)) < 0.5
    # Limits from -40 to +40 standard deviations of the first component.
    sd0 = np.sqrt(np.einsum("bmp,bpq,bmq->bm", design[:, 0], mix.sigma[:, 0], design[:, 0]) + noise)
    mean0 = np.einsum("bmp,bp->bm", design[:, 0], mix.loc[:, 0]) + offset[:, 0]
    limit = mean0 + sd0 * rng.choice([-40.0, -8.0, -1.0, 0.0, 1.0, 8.0, 40.0], size=(b, m))
    got = (
        mix.as_torch()
        .component_censored_log_prob(
            torch.from_numpy(limit),
            torch.from_numpy(design),
            torch.from_numpy(noise),
            offset=torch.from_numpy(offset),
            upper=torch.from_numpy(upper),
        )
        .numpy()
    )
    mean = np.einsum("bkmp,bkp->bkm", design, mix.loc) + offset
    var = np.einsum("bkmp,bkpq,bkmq->bkm", design, mix.sigma, design) + noise[:, None, :]
    zz = (limit[:, None, :] - mean) / np.sqrt(var)
    zz = np.where(upper[:, None, :], zz, -zz)
    terms = stats.norm.logcdf(zz) if math.isinf(df) else stats.t.logcdf(zz, df)
    ref = terms.sum(-1)
    c = ParityCase(
        f"censored/{form}/df={df:g}",
        "censored_log_prob",
        "scipy.stats.t.logcdf / norm.logcdf",
        form,
        df,
        k,
        p,
        tol=TOL["censored_log_prob"],
    )
    return _finish(c, got, ref, start)


def case_condition(rng: np.random.Generator, form: str, df: float, noise_var: float) -> ParityCase:
    """``x | y`` with ``y = x_j + e`` against the (P+1)-variate joint Student-t (scipy)."""
    start = time.perf_counter()
    b, k, p = 24, 3, 4
    mix = _random_mix(rng, b, k, p, form, df)
    j = int(rng.integers(p))
    y = mix.loc[:, 0, j] + rng.normal(scale=2.0, size=b)
    noise = np.full(b, noise_var)
    cond = mix.as_torch().condition(j, torch.from_numpy(y), torch.from_numpy(noise))
    # Evaluation points near the conditional location of a random component.
    pts = _points(
        rng, _Mix(mix.logits, cond.loc.numpy(), mix.factor, mix.sigma, form, df), far=False
    )
    got = cond.log_prob(torch.from_numpy(pts)).numpy()
    ref = np.empty(b)
    for i in range(b):
        joint, marg = [], []
        for c_ in range(k):
            s = mix.sigma[i, c_]
            big = np.zeros((p + 1, p + 1))
            big[:p, :p] = s
            big[:p, p] = big[p, :p] = s[:, j]
            big[p, p] = s[j, j] + noise_var
            mu = np.append(mix.loc[i, c_], mix.loc[i, c_, j])
            joint.append(_scipy_component(np.append(pts[i], y[i]), mu, big, df))
            marg.append(_scipy_component(np.array([y[i]]), mu[p : p + 1], big[p:, p:], df))
        ref[i] = _mixture(mix.log_w[i], np.array(joint)) - _mixture(mix.log_w[i], np.array(marg))
    c = ParityCase(
        f"condition/{form}/df={df:g}/noise={noise_var:g}",
        "condition_log_prob",
        "scipy (P+1)-variate joint t: log p(x, y) - log p(y)",
        form,
        df,
        k,
        p,
        tol=TOL["condition_log_prob"],
        extra={"index": j, "noise_var": noise_var},
    )
    return _finish(c, got, ref, start)


def case_condition_unchanged(rng: np.random.Generator) -> ParityCase:
    """Rows with a non-finite value or noise must come back bit-identical."""
    start = time.perf_counter()
    mix = _random_mix(rng, 8, 3, 3, "scale_tril", 4.0)
    tm = mix.as_torch()
    value = torch.tensor([math.nan, 0.1, math.inf, 0.3, 0.0, 1.0, -1.0, 2.0], dtype=torch.float64)
    noise = torch.tensor([0.1, math.nan, 0.1, -1.0, 0.1, 0.1, 0.1, 0.1], dtype=torch.float64)
    cond = tm.condition(1, value, noise)
    bad = slice(0, 4)
    got = np.concatenate(
        [
            cond.loc[bad].numpy().ravel(),
            cond.scale_tril[bad].numpy().ravel(),
            cond.log_weights[bad].numpy().ravel(),
            cond.df[bad].numpy().ravel(),
        ]
    )
    ref = np.concatenate(
        [
            tm.loc[bad].numpy().ravel(),
            tm.scale_tril[bad].numpy().ravel(),
            tm.log_weights[bad].numpy().ravel(),
            tm.df[bad].numpy().ravel(),
        ]
    )
    c = ParityCase(
        "condition/non-finite rows unchanged",
        "condition_unchanged",
        "identity",
        "scale_tril",
        4.0,
        3,
        3,
        tol=TOL["condition_unchanged"],
    )
    return _finish(c, got, ref, start)


def _marginal_ref(mix: _Mix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(log w [B, K], loc [B, K, P], marginal scale [B, K, P])``."""
    scale = np.sqrt(np.diagonal(mix.sigma, axis1=-2, axis2=-1))
    return mix.log_w, mix.loc, scale


def _std_logcdf(z: np.ndarray, df: float) -> np.ndarray:
    return stats.norm.logcdf(z) if math.isinf(df) else stats.t.logcdf(z, df)


def _std_logsf(z: np.ndarray, df: float) -> np.ndarray:
    return stats.norm.logsf(z) if math.isinf(df) else stats.t.logsf(z, df)


def case_marginal_cdf(rng: np.random.Generator, form: str, df: float, k: int) -> list[ParityCase]:
    start = time.perf_counter()
    b, p = 32, 3
    mix = _random_mix(rng, b, k, p, form, df)
    log_w, loc, scale = _marginal_ref(mix)
    zgrid = rng.choice([-60.0, -12.0, -3.0, -1.0, 0.0, 0.5, 2.0, 12.0, 60.0], size=(b, p))
    x = loc[:, 0, :] + zgrid * scale[:, 0, :]
    got = mix.as_torch().marginal_cdf(torch.from_numpy(x)).numpy()
    z = (x[:, None, :] - loc) / scale  # [B, K, P]
    log_cdf = special.logsumexp(log_w[:, :, None] + _std_logcdf(z, df), axis=1)
    ref = np.exp(log_cdf)
    name = f"marginal_cdf/{form}/df={df:g}/K={k}"
    c_abs = _finish(
        ParityCase(
            name,
            "marginal_cdf",
            "sum_k w_k scipy.stats.t.cdf",
            form,
            df,
            k,
            p,
            tol=TOL["marginal_cdf"],
        ),
        got,
        ref,
        start,
    )
    lower = ref < 0.5
    c_rel = ParityCase(
        name + "/lower-tail relative",
        "marginal_cdf_lower_tail_rel",
        "sum_k w_k scipy.stats.t.cdf (relative, F < 0.5)",
        form,
        df,
        k,
        p,
        tol=TOL["marginal_cdf_lower_tail_rel"],
    )
    c_rel.max_abs_err, c_rel.max_rel_err, _, c_rel.n_evals = _errors(got[lower], ref[lower])
    c_rel.max_scaled_err = c_rel.max_rel_err
    c_rel.passed = c_rel.max_scaled_err <= c_rel.tol
    c_rel.extra["min_ref_cdf"] = float(ref[lower].min()) if np.any(lower) else None
    return [c_abs, c_rel]


QUANTILE_LEVELS: tuple[float, ...] = (
    1e-10,
    1e-6,
    1e-3,
    0.025,
    0.16,
    0.5,
    0.84,
    0.975,
    0.999,
    1 - 1e-6,
)


def _ref_quantile(
    log_w: np.ndarray, loc: np.ndarray, scale: np.ndarray, df: float, q: float
) -> float:
    """Mixture quantile by ``brentq`` on the log-CDF (lower half) or log-survival (upper half)."""
    if q <= 0.5:
        comp_q = loc + scale * (stats.norm.ppf(q) if math.isinf(df) else stats.t.ppf(q, df))

        def g(x: float) -> float:
            return float(
                special.logsumexp(log_w + _std_logcdf((x - loc) / scale, df)) - math.log(q)
            )
    else:
        comp_q = loc + scale * (stats.norm.isf(1 - q) if math.isinf(df) else stats.t.isf(1 - q, df))

        def g(x: float) -> float:
            return float(
                math.log1p(-q) - special.logsumexp(log_w + _std_logsf((x - loc) / scale, df))
            )

    lo, hi = float(comp_q.min()), float(comp_q.max())
    if hi - lo <= 1e-15 * max(1.0, abs(lo)):
        return 0.5 * (lo + hi)
    pad = 1e-9 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    return float(optimize.brentq(g, lo, hi, xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=500))


def case_marginal_quantile(
    rng: np.random.Generator, form: str, df: float, k: int, separated: bool = False
) -> ParityCase:
    """Quantile error relative to ``|x| + sigma_bar`` (the torchregress stopping scale)."""
    start = time.perf_counter()
    b, p = 8, 2
    mix = _random_mix(
        rng,
        b,
        k,
        p,
        form,
        df,
        spread=6.0 if separated else 2.0,
        scale_range=(0.05, 0.3) if separated else (0.3, 1.5),
    )
    log_w, loc, scale = _marginal_ref(mix)
    got = mix.as_torch().marginal_quantile(list(QUANTILE_LEVELS)).numpy()  # [B, P, Q]
    ref = np.empty_like(got)
    sbar = np.einsum("bk,bkp->bp", np.exp(log_w), scale)
    for i in range(b):
        for j in range(p):
            for qi, q in enumerate(QUANTILE_LEVELS):
                ref[i, j, qi] = _ref_quantile(log_w[i], loc[i, :, j], scale[i, :, j], df, q)
    denom = np.abs(ref) + sbar[:, :, None]
    err = np.abs(got - ref) / denom
    # Backward error: how far F(x_got) is from q under the scipy CDF. Solving F(x) = q in
    # CDF space resolves 1 - q only to ~eps / (1 - q), so for upper levels the absolute
    # backward error (a few ulp of F) is the attainable accuracy.
    levels = np.asarray(QUANTILE_LEVELS)
    zz = (got[:, :, None, :] - loc.transpose(0, 2, 1)[:, :, :, None]) / scale.transpose(0, 2, 1)[
        :, :, :, None
    ]
    lw = log_w[:, None, :, None]
    log_f = special.logsumexp(lw + _std_logcdf(zz, df), axis=2)  # [B, P, Q]
    log_s = special.logsumexp(lw + _std_logsf(zz, df), axis=2)
    lower = levels <= 0.5
    back = np.where(
        lower,
        np.abs(np.expm1(log_f - np.log(levels))),
        np.abs(np.exp(log_s) - (1.0 - levels)),
    )
    ok = (err <= TOL["marginal_quantile"]) | np.where(
        lower, back <= 1e-9, back <= 8 * np.finfo(float).eps
    )
    c = ParityCase(
        f"quantile/{form}/df={df:g}/K={k}" + ("/separated" if separated else ""),
        "marginal_quantile",
        "scipy.optimize.brentq on the scipy.stats.t mixture log-CDF",
        form,
        df,
        k,
        p,
        tol=TOL["marginal_quantile"],
        extra={
            "levels": list(QUANTILE_LEVELS),
            "worst_level": float(QUANTILE_LEVELS[int(np.argmax(err.max(axis=(0, 1))))]),
            "max_backward_rel_lower": float(back[..., lower].max()),
            "max_backward_abs_upper": float(back[..., ~lower].max()),
            "n_forward_above_tol": int((err > TOL["marginal_quantile"]).sum()),
        },
    )
    c.max_abs_err = float(np.abs(got - ref).max())
    c.max_rel_err = float((np.abs(got - ref) / np.maximum(np.abs(ref), 1e-300)).max())
    c.max_scaled_err = float(err.max()) if np.all(np.isfinite(err)) else math.inf
    c.n_evals = int(ref.size)
    c.passed = bool(ok.all())
    c.seconds = time.perf_counter() - start
    return c


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def case_mdn_layout(
    rng: np.random.Generator,
    covariance_type: str,
    df: float,
    parameterization: str,
    learn_df: bool = False,
) -> ParityCase:
    """``MixtureDensityLoss`` per-row NLL against scipy on an independent NumPy decode."""
    start = time.perf_counter()
    k, p, b, min_std = 3, 3, 32, 1e-3
    loss = MixtureDensityLoss(
        n_components=k,
        n_features=p,
        covariance_type=covariance_type,
        df=df,
        learn_df=learn_df,
        full_parameterization=parameterization,
        reduction="none",
        min_std=min_std,
    ).double()
    df_used = float(
        torch.as_tensor(loss.df).detach()
    )  # a learnable df is stored in float32: not exactly ``df``
    y_pred = rng.normal(scale=0.7, size=(b, loss.expected_output_size))
    y = rng.normal(scale=1.5, size=(b, p))
    got = loss(torch.from_numpy(y_pred), torch.from_numpy(y)).detach().numpy()
    logits = y_pred[:, :k]
    log_w = logits - special.logsumexp(logits, axis=-1, keepdims=True)
    means = y_pred[:, k : k + k * p].reshape(b, k, p)
    rest = y_pred[:, k + k * p :]
    if covariance_type == "diagonal":
        std = _softplus(rest.reshape(b, k, p)) + min_std
        sigma = np.einsum("bkp,pq->bkpq", std**2, np.eye(p))
    else:
        rows, cols = np.tril_indices(p)  # same row-major order as torch.tril_indices
        vals = rest.reshape(b, k, -1)
        tri = np.zeros((b, k, p, p))
        tri[:, :, rows, cols] = vals
        d = np.arange(p)
        tri[:, :, d, d] = _softplus(tri[:, :, d, d]) + min_std
        gram = tri @ np.swapaxes(tri, -1, -2)
        sigma = gram if parameterization == "covariance" else np.linalg.inv(gram)
    ref = np.empty(b)
    for i in range(b):
        comp = np.array(
            [_scipy_component(y[i], means[i, j], sigma[i, j], df_used) for j in range(k)]
        )
        ref[i] = -_mixture(log_w[i], comp)
    c = ParityCase(
        f"mdn/{covariance_type}/{parameterization}/df={df:g}" + ("/learn_df" if learn_df else ""),
        "mdn_layout",
        "NumPy decode of the output layout + scipy.stats.multivariate_t",
        covariance_type,
        df,
        k,
        p,
        tol=TOL["mdn_layout"],
        extra={"df_used": df_used},
    )
    return _finish(c, got, ref, start)


def case_moments(rng: np.random.Generator, form: str, df: float) -> ParityCase:
    start = time.perf_counter()
    mix = _random_mix(rng, 16, 3, 3, form, df)
    tm = mix.as_torch()
    w = np.exp(mix.log_w)
    kappa = 1.0 if math.isinf(df) else df / (df - 2.0)
    mean = np.einsum("bk,bkp->bp", w, mix.loc)
    dev = mix.loc - mean[:, None, :]
    cov = np.einsum("bk,bkpq->bpq", w, kappa * mix.sigma + dev[..., :, None] * dev[..., None, :])
    got = np.concatenate(
        [tm.mean.numpy().ravel(), tm.covariance_matrix.numpy().ravel(), tm.variance.numpy().ravel()]
    )
    ref = np.concatenate([mean.ravel(), cov.ravel(), np.diagonal(cov, axis1=-2, axis2=-1).ravel()])
    c = ParityCase(
        f"moments/{form}/df={df:g}",
        "moments",
        "closed form sum_k w_k (nu/(nu-2) Sigma_k + dev dev^T)",
        form,
        df,
        3,
        3,
        tol=TOL["moments"],
    )
    return _finish(c, got, ref, start)


def case_float32(rng: np.random.Generator, form: str, df: float) -> ParityCase:
    start = time.perf_counter()
    mix = _random_mix(rng, 64, 3, 5, form, df)
    x = _points(rng, mix, far=False)
    got = mix.as_torch(torch.float32).log_prob(torch.from_numpy(x).float()).double().numpy()
    ref = _mixture(mix.log_w, _scipy_components(mix, x))
    c = ParityCase(
        f"float32/{form}/df={df:g}",
        "float32_log_prob",
        "scipy.stats.multivariate_t (float64 reference)",
        form,
        df,
        3,
        5,
        tol=TOL["float32_log_prob"],
    )
    return _finish(c, got, ref, start)


def case_gaussian_limit(rng: np.random.Generator, form: str, df: float) -> ParityCase:
    """``df -> inf`` limit against ``multivariate_normal``: error must shrink as ``O(1/df)``."""
    start = time.perf_counter()
    mix = _random_mix(rng, 48, 3, 4, form, df)
    x = _points(rng, mix, far=False)
    got = mix.as_torch().log_prob(torch.from_numpy(x)).numpy()
    gauss = _Mix(mix.logits, mix.loc, mix.factor, mix.sigma, form, math.inf)
    ref = _mixture(mix.log_w, _scipy_components(gauss, x))
    c = ParityCase(
        f"gaussian_limit/{form}/df={df:g}",
        "gaussian_limit",
        "scipy.stats.multivariate_normal (error x df reported)",
        form,
        df,
        3,
        4,
        tol=TOL["gaussian_limit"],
    )
    _finish(c, got, ref, start)
    # Scale the error by df: an O(1/df) convergence keeps this bounded.
    c.extra["abs_err_times_df"] = c.max_abs_err * df
    c.max_scaled_err = c.max_abs_err * df
    c.passed = c.max_scaled_err <= c.tol
    return c


def case_gradcheck(form: str) -> ParityCase:
    start = time.perf_counter()
    g = torch.Generator().manual_seed(7)
    b, k, p = 3, 2, 3
    logits = torch.randn(b, k, generator=g, dtype=torch.float64, requires_grad=True)
    loc = torch.randn(b, k, p, generator=g, dtype=torch.float64, requires_grad=True)
    if form == "scale_diag":
        fac = (torch.rand(b, k, p, generator=g, dtype=torch.float64) + 0.5).requires_grad_(True)
    else:
        fac = (
            torch.randn(b, k, p, p, generator=g, dtype=torch.float64).tril(-1) * 0.3
            + torch.diag_embed(torch.rand(b, k, p, generator=g, dtype=torch.float64) + 0.5)
        ).requires_grad_(True)
    df = torch.tensor([3.0, 7.5], dtype=torch.float64, requires_grad=True)
    x = torch.randn(b, p, generator=g, dtype=torch.float64) * 2

    def fn(lg: torch.Tensor, lc: torch.Tensor, fc: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
        fc_used = fc if form == "scale_diag" else fc.tril()
        return build(lg, lc, form, fc_used, nu).log_prob(x)

    ok = bool(
        torch.autograd.gradcheck(
            fn, (logits, loc, fac, df), eps=1e-6, atol=1e-7, rtol=1e-6, raise_exception=False
        )
    )
    c = ParityCase(
        f"gradcheck/{form}",
        "gradcheck",
        "torch.autograd.gradcheck (finite differences, float64)",
        form,
        math.nan,
        k,
        p,
        n_evals=1,
        tol=0.0,
        passed=ok,
        max_scaled_err=0.0 if ok else math.inf,
        max_abs_err=0.0 if ok else math.inf,
        max_rel_err=0.0 if ok else math.inf,
    )
    c.seconds = time.perf_counter() - start
    return c


def case_sample_ks(rng: np.random.Generator, form: str, df: float, n: int = 200_000) -> ParityCase:
    """Kolmogorov-Smirnov test of samples against the scipy marginal CDF (fixed seed)."""
    start = time.perf_counter()
    mix = _random_mix(rng, 1, 3, 2, form, df)
    log_w, loc, scale = _marginal_ref(mix)
    torch.manual_seed(int(rng.integers(2**31)))
    draws = mix.as_torch().sample((n,)).numpy()[:, 0, :]  # [n, P]
    pvals = []
    for j in range(2):

        def cdf(x: np.ndarray, j: int = j) -> np.ndarray:
            z = (np.asarray(x)[:, None] - loc[0, :, j]) / scale[0, :, j]
            return np.exp(special.logsumexp(log_w[0] + _std_logcdf(z, df), axis=-1))

        pvals.append(float(stats.kstest(draws[:, j], cdf).pvalue))
    c = ParityCase(
        f"sample_ks/{form}/df={df:g}",
        "sample_ks",
        "scipy.stats.kstest vs scipy mixture CDF (pass: p > 1e-3)",
        form,
        df,
        3,
        2,
        n_evals=n,
        tol=0.0,
    )
    c.extra["ks_pvalues"] = pvals
    c.passed = min(pvals) > 1e-3
    c.max_scaled_err = 0.0 if c.passed else 1.0
    c.seconds = time.perf_counter() - start
    return c


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def _plan(smoke: bool) -> list[Callable[[np.random.Generator], ParityCase | list[ParityCase]]]:
    dfs: Sequence[float] = (
        (1.0, 5.0, math.inf) if smoke else (0.7, 1.0, 3.0, 5.0, 30.0, 1e3, 1e6, math.inf)
    )
    ks: Sequence[int] = (3,) if smoke else (1, 3)
    ps: Sequence[int] = (3,) if smoke else (1, 3, 5)
    plan: list[Callable[[np.random.Generator], ParityCase | list[ParityCase]]] = []
    for form in FORMS:
        for df in dfs:
            for k in ks:
                for p in ps:
                    plan.append(lambda r, f=form, d=df, k=k, p=p: case_log_prob(r, f, d, k, p))
        for k in ks:
            plan.append(lambda r, f=form, k=k: case_torch_distributions(r, f, math.inf, k, 4))
        for df in (3.0, math.inf) if smoke else (1.0, 3.0, 30.0, math.inf):
            plan.append(lambda r, f=form, d=df: case_masked(r, f, d, 3, 4))
            plan.append(lambda r, f=form, d=df: case_censored(r, f, d))
            plan.append(
                lambda r, f=form, d=df: case_moments(r, f, d) if d > 2 else case_moments(r, f, 30.0)
            )
            for n_obs in (3, 7):
                plan.append(lambda r, f=form, d=df, n=n_obs: case_observation(r, f, d, n))
            for noise in (1e-4, 0.1, 10.0) if not smoke else (0.1,):
                plan.append(lambda r, f=form, d=df, n=noise: case_condition(r, f, d, n))
            for k in ks:
                plan.append(lambda r, f=form, d=df, k=k: case_marginal_cdf(r, f, d, k))
        for df in (1.0, 5.0, math.inf) if smoke else (0.7, 1.0, 3.0, 5.0, 30.0, math.inf):
            for k in ks:
                plan.append(lambda r, f=form, d=df, k=k: case_marginal_quantile(r, f, d, k))
            plan.append(lambda r, f=form, d=df: case_marginal_quantile(r, f, d, 3, separated=True))
        for df in (5.0, math.inf):
            plan.append(lambda r, f=form, d=df: case_float32(r, f, d))
        for df in (1e3, 1e5, 1e7):
            plan.append(lambda r, f=form, d=df: case_gaussian_limit(r, f, d))
        plan.append(lambda r, f=form: case_gradcheck(f))
        plan.append(lambda r, f=form: case_sample_ks(r, f, 3.0, 50_000 if smoke else 200_000))
    if not smoke:
        plan.append(lambda r: case_torch_distributions(r, "scale_diag", 0.8, 3, 1))
        for form in FORMS:
            for df in (1e3, 1e6, 1e8, 1e12):
                plan.append(lambda r, f=form, d=df: case_log_prob_mpmath(r, f, d))
    plan.append(lambda r: case_torch_distributions(r, "scale_diag", 4.0, 3, 1))
    plan.append(case_condition_unchanged)
    for cov in ("diagonal", "full"):
        for df in (5.0, math.inf):
            params = ("precision", "covariance") if cov == "full" else ("precision",)
            for par in params:
                plan.append(lambda r, c=cov, d=df, pp=par: case_mdn_layout(r, c, d, pp))
    plan.append(lambda r: case_mdn_layout(r, "full", 5.0, "precision", learn_df=True))
    return plan


def run_parity(*, smoke: bool = False, seed: int = 20261119) -> dict[str, Any]:
    """Run every parity case; returns ``{"rows", "summary"}``."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    rows: list[dict[str, Any]] = []
    for fn in _plan(smoke):
        out = fn(rng)
        for c in out if isinstance(out, list) else [out]:
            rows.append(c.to_row())
    failed = [r["case"] for r in rows if not r["passed"]]
    return {
        "rows": rows,
        "summary": {
            "n_cases": len(rows),
            "n_failed": len(failed),
            "failed": failed,
            "tolerances": {k: _jsonable(v) for k, v in TOL.items()},
            "seed": seed,
        },
    }


def summarize_by_op(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Worst errors per operation (and form) for the report table."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["op"], r["form"]), []).append(r)

    def num(v: Any) -> float:
        return float(v) if not isinstance(v, str) else float(v.replace("inf", "inf"))

    out = []
    for (op, form), rs in groups.items():
        out.append(
            {
                "op": op,
                "form": form,
                "n_cases": len(rs),
                "n_failed": sum(not r["passed"] for r in rs),
                "max_abs_err": max(num(r["max_abs_err"]) for r in rs),
                "max_rel_err": max(num(r["max_rel_err"]) for r in rs),
                "max_scaled_err": max(num(r["max_scaled_err"]) for r in rs),
                "tol": num(rs[0]["tol"]),
                "reference": rs[0]["reference"],
            }
        )
    return out

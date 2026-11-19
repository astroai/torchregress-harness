"""Timing grid for ``StudentTMixture`` against naive and ``torch.distributions`` baselines.

Per configuration ``(B rows, K components, P labels, D observations)``, float32,
full scale-Cholesky components, ``df = 5`` unless stated (best of ``repeats``
after one warm-up; operations slower than ``SLOW_S`` are timed once):

=================  ==========================================================
``logp_t``          fwd+bwd of ``log_prob`` (``scale_tril``, ``df = 5``)
``logp_prec_t``     same in the ``precision_tril`` form (the MDN training path)
``logp_gauss``      same with ``df = inf``
``logp_torchdist``  fwd+bwd of ``MixtureSameFamily(MultivariateNormal)`` (``df = inf`` baseline)
``logp_loop``       fwd+bwd of a Python loop over components (``df = 5`` baseline)
``obs``             fwd+bwd of the mixture NLL of ``D`` noisy linear observations
``obs_loop``        same with a per-component loop and a dense ``D x D`` Cholesky
``cond``            ``condition`` on one noisy coordinate (no grad)
``cond_loop``       per-component loop forming ``Sigma - c c^T / s`` and its Cholesky
``quant``           ``marginal_quantile`` at 16/50/84 % for every coordinate
``quant_bisect``    60-step bisection on the same exact ``marginal_cdf`` (B <= 1e4)
=================  ==========================================================

``D``-independent operations are timed once per ``(B, K, P)`` (at the first ``D``).
"""

from __future__ import annotations

import gc
import itertools
import math
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torchregress.losses import StudentTMixture

from .parity import build

DF = 5.0
SLOW_S = 3.0
QUANT_LEVELS = [0.16, 0.5, 0.84]
BISECT_MAX_ROWS = 10_000

FULL_GRID: dict[str, list[int]] = {
    "B": [1000, 10000, 100000],
    "K": [1, 3, 8],
    "P": [5, 16],
    "D": [5, 20],
}
SMOKE_GRID: dict[str, list[int]] = {"B": [1000], "K": [1, 3], "P": [5], "D": [5, 20]}

#: (op, baseline) speed-up pairs summarised in the report.
SPEEDUPS: tuple[tuple[str, str], ...] = (
    ("logp_t", "logp_loop"),
    ("logp_gauss", "logp_torchdist"),
    ("obs", "obs_loop"),
    ("cond", "cond_loop"),
    ("quant", "quant_bisect"),
    ("logp_t", "logp_gauss"),
)


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _time(fn: Callable[[], object], repeats: int, device: str) -> float:
    start = time.perf_counter()
    fn()
    _sync(device)
    first = time.perf_counter() - start
    if first > SLOW_S:
        return first
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        _sync(device)
        best = min(best, time.perf_counter() - start)
    return best


def make_data(b: int, k: int, p: int, d: int, device: str, seed: int = 0) -> dict[str, Tensor]:
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(b, k, p, p, generator=g) * 0.2
    out = {
        "logits": torch.randn(b, k, generator=g),
        "loc": torch.randn(b, k, p, generator=g),
        "tril": raw.tril(-1) + torch.diag_embed(torch.rand(b, k, p, generator=g) + 0.5),
        "x": torch.randn(b, p, generator=g),
        "design": torch.randn(b, k, d, p, generator=g) / math.sqrt(p),
        "noise": torch.rand(b, d, generator=g) * 0.1 + 0.01,
        "z": torch.randn(b, d, generator=g),
        "valid": torch.rand(b, d, generator=g) > 0.2,
    }
    return {name: t.to(device) for name, t in out.items()}


def _t_logdensity(q: Tensor, half_logdet: Tensor, df: float, dim: Tensor | float) -> Tensor:
    return (
        torch.lgamma(torch.as_tensor((df + dim) / 2))
        - math.lgamma(df / 2)
        - torch.as_tensor(dim) / 2 * math.log(df * math.pi)
        - half_logdet
        - (df + torch.as_tensor(dim)) / 2 * torch.log1p(q / df)
    )


def loop_log_prob(logits: Tensor, loc: Tensor, tril: Tensor, x: Tensor, df: float = DF) -> Tensor:
    """Reference: per-component Student-t log density, Python loop over ``K``."""
    comps = []
    p = loc.shape[-1]
    for j in range(loc.shape[1]):
        u = torch.linalg.solve_triangular(tril[:, j], (x - loc[:, j]).unsqueeze(-1), upper=False)
        q = u.square().sum((-2, -1))
        half_logdet = torch.log(torch.diagonal(tril[:, j], dim1=-2, dim2=-1)).sum(-1)
        comps.append(_t_logdensity(q, half_logdet, df, float(p)))
    return torch.logsumexp(torch.log_softmax(logits, -1) + torch.stack(comps, -1), -1)


def loop_observation_nll(
    logits: Tensor,
    loc: Tensor,
    tril: Tensor,
    design: Tensor,
    noise: Tensor,
    z: Tensor,
    valid: Tensor,
) -> Tensor:
    """Reference: per-component dense ``D x D`` Student-t observation likelihood."""
    vf = valid.to(z.dtype)
    comps = []
    for j in range(loc.shape[1]):
        a = design[:, j] * vf[:, :, None]
        al = a @ tril[:, j]
        cov = al @ al.mT + torch.diag_embed(torch.where(valid, noise, torch.ones_like(noise)))
        chol = torch.linalg.cholesky(cov)
        r = torch.where(valid, z - (design[:, j] @ loc[:, j, :, None]).squeeze(-1), 0.0)
        sol = torch.linalg.solve_triangular(chol, r.unsqueeze(-1), upper=False).squeeze(-1)
        half_logdet = torch.log(torch.diagonal(chol, dim1=1, dim2=2)).sum(-1)
        comps.append(_t_logdensity(sol.square().sum(-1), half_logdet, DF, vf.sum(-1)))
    return -torch.logsumexp(torch.log_softmax(logits, -1) + torch.stack(comps, -1), -1)


def loop_condition(
    logits: Tensor, loc: Tensor, tril: Tensor, j: int, y: Tensor, n: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Reference conditioning: dense ``Sigma - c c^T / s`` and a Cholesky per component."""
    new_loc, new_l, pred = [], [], []
    for k in range(loc.shape[1]):
        sig = tril[:, k] @ tril[:, k].mT
        c = sig[:, :, j]
        s = sig[:, j, j] + n
        r = y - loc[:, k, j]
        q = r.square() / s
        new_loc.append(loc[:, k] + c * (r / s)[:, None])
        cov = (sig - c[:, :, None] * c[:, None, :] / s[:, None, None]) * ((DF + q) / (DF + 1))[
            :, None, None
        ]
        new_l.append(torch.linalg.cholesky(cov))
        pred.append(_t_logdensity(q, 0.5 * torch.log(s), DF, 1.0))
    logw = torch.log_softmax(torch.log_softmax(logits, -1) + torch.stack(pred, -1), -1)
    return logw, torch.stack(new_loc, 1), torch.stack(new_l, 1)


def bisect_quantiles(mix: StudentTMixture, levels: Sequence[float], steps: int = 60) -> Tensor:
    """Baseline: bisection on the exact mixture ``marginal_cdf`` (``[Q, B, P]``)."""
    scale = mix.component_scale
    lo = (mix.loc - 1e4 * scale).amin(-2)
    hi = (mix.loc + 1e4 * scale).amax(-2)
    q = torch.as_tensor(levels, dtype=lo.dtype, device=lo.device).view(-1, *([1] * lo.dim()))
    lo = lo.expand(len(levels), *lo.shape).clone()
    hi = hi.expand(len(levels), *hi.shape).clone()
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        below = mix.marginal_cdf(mid) < q
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    return 0.5 * (lo + hi)


def run_config(
    b: int, k: int, p: int, d: int, device: str, repeats: int, d_independent: bool
) -> dict[str, Any]:
    t = make_data(b, k, p, d, device)
    loc = t["loc"].clone().requires_grad_(True)
    tril = t["tril"].clone().requires_grad_(True)
    out: dict[str, Any] = {"B": b, "K": k, "P": p, "D": d}

    def clear() -> None:
        loc.grad = tril.grad = None

    def obs() -> None:
        clear()
        mix = StudentTMixture(t["logits"], loc, scale_tril=tril, df=DF)
        comp = mix.component_observation_log_prob(t["z"], t["design"], t["noise"], valid=t["valid"])
        (-mix.mixture_log_prob(comp)).sum().backward()

    def obs_loop() -> None:
        clear()
        loop_observation_nll(
            t["logits"], loc, tril, t["design"], t["noise"], t["z"], t["valid"]
        ).sum().backward()

    out["obs"] = _time(obs, repeats, device)
    out["obs_loop"] = _time(obs_loop, repeats, device)
    if not d_independent:
        return out

    def logp(df: float, form: str = "scale_tril") -> Callable[[], None]:
        def fn() -> None:
            clear()
            build(t["logits"], loc, form, tril, df).log_prob(t["x"]).sum().backward()

        return fn

    def logp_torchdist() -> None:
        clear()
        D = torch.distributions
        dist = D.MixtureSameFamily(
            D.Categorical(logits=t["logits"]), D.MultivariateNormal(loc, scale_tril=tril)
        )
        dist.log_prob(t["x"]).sum().backward()

    def logp_loop() -> None:
        clear()
        loop_log_prob(t["logits"], loc, tril, t["x"]).sum().backward()

    out["logp_t"] = _time(logp(DF), repeats, device)
    out["logp_prec_t"] = _time(logp(DF, "precision_tril"), repeats, device)
    out["logp_gauss"] = _time(logp(math.inf), repeats, device)
    out["logp_torchdist"] = _time(logp_torchdist, repeats, device)
    out["logp_loop"] = _time(logp_loop, repeats, device)
    with torch.no_grad():
        mix = StudentTMixture(t["logits"], t["loc"], scale_tril=t["tril"], df=DF)
        y, n = t["z"][:, 0], t["noise"][:, 0]
        out["cond"] = _time(lambda: mix.condition(0, y, n), repeats, device)
        out["cond_loop"] = _time(
            lambda: loop_condition(t["logits"], t["loc"], t["tril"], 0, y, n), repeats, device
        )
        out["quant"] = _time(lambda: mix.marginal_quantile(QUANT_LEVELS), 1, device)
        if b <= BISECT_MAX_ROWS:
            out["quant_bisect"] = _time(lambda: bisect_quantiles(mix, QUANT_LEVELS), 1, device)
            exact = mix.marginal_quantile(QUANT_LEVELS).double()
            bis = bisect_quantiles(mix, QUANT_LEVELS).permute(1, 2, 0).double()
            out["quant_bisect_maxdiff"] = float((exact - bis).abs().max())
    return out


def run_perf(
    *,
    smoke: bool = False,
    device: str = "cpu",
    repeats: int = 3,
    grid: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    """Run the timing grid; ``{"status": "skipped"}`` when the device is unavailable."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        return {
            "status": "skipped",
            "reason": "CUDA not available on this host",
            "rows": [],
            "device": device,
        }
    grid = grid or (SMOKE_GRID if smoke else FULL_GRID)
    rows = []
    start = time.perf_counter()
    for b, k, p in itertools.product(grid["B"], grid["K"], grid["P"]):
        for d in grid["D"]:
            row = run_config(b, k, p, d, device, repeats, d_independent=d == grid["D"][0])
            rows.append(row)
            print(
                "  ".join(
                    f"{key}={val:.4g}" if isinstance(val, float) else f"{key}={val}"
                    for key, val in row.items()
                ),
                flush=True,
            )
            gc.collect()
    return {
        "status": "ok",
        "device": device,
        "threads": torch.get_num_threads(),
        "grid": grid,
        "df": DF,
        "dtype": "float32",
        "rows": rows,
        "speedups": speedup_summary(rows),
        "wall_s": time.perf_counter() - start,
    }


def speedup_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Geometric-mean / min / max of ``baseline / op`` over configurations, per pair."""
    out = []
    for op, base in SPEEDUPS:
        ratios = [r[base] / r[op] for r in rows if r.get(op) and r.get(base)]
        if not ratios:
            continue
        arr = np.asarray(ratios)
        out.append(
            {
                "op": op,
                "baseline": base,
                "n": int(arr.size),
                "geomean": float(np.exp(np.log(arr).mean())),
                "min": float(arr.min()),
                "max": float(arr.max()),
            }
        )
    return out

"""Statistical comparison of density heads (same trunk, same data, several seeds).

Each job is one ``(task, head, seed)``: the task draw and the network
initialisation depend only on the seed, so jobs of the same seed are *paired*
(identical data). Training: Adam (``lr = 1e-3``; a learnable ``df`` gets its own
``lr = 1e-2``), batch 256, gradient clipping at 5, 15 % validation carve,
early stopping on validation NLL (patience 20) with the best weights restored.
Targets are standardised on the training rows; metrics are reported in task
units (original units for synthetic tasks, so the oracle NLL is comparable).

Metrics on the held-out rows:

* ``NLL`` (and ``NLL_excess = NLL - oracle NLL`` on synthetic tasks);
* ``CRPS``: mean over targets of the marginal CRPS (fair estimator, 200 draws,
  ``torchregress.metrics.crps_from_samples``); ``ES``: energy score
  (``torchregress.metrics.energy_score``, same draws);
* ``Cov68`` / ``Cov95`` / ``Cov99``: coverage of the central marginal intervals,
  pooled over targets, from the PIT values (exact marginal CDF for mixtures, 300
  draws for the flow); ``TailRatio = (1 - Cov99) / 0.01`` (1 is calibrated
  extreme tails); ``PIT_KS``: mean over targets of the KS distance of the PIT
  values from uniform;
* ``MAE`` / ``NMAD`` of the marginal median (mean over targets);
* draw-based metrics use the first ``EVAL_ROWS`` test rows (plus every row of a
  small subset such as ``rare``); NLL uses all test rows;
* for tasks with a ``rare`` subset (true membership): ``NLL_rare``,
  ``NLL_excess_rare``, and on the tail coordinate ``Cov68_rare``,
  ``Cov95_rare``, ``Bias_rare`` (mean of median - y) and ``CRPS_rare``; the same
  for the ``main`` subset;
* ``rare_tail`` only, against the oracle: ``Cov68/95_rare_oracle`` and
  ``Bias_rare_oracle`` (the true density's own coverage / median bias on the rare
  rows: membership is only partly predictable from ``x``, so this is the
  information limit), ``AbsCovGap95_rare`` / ``AbsBiasGap_rare`` (distance to it);
  candidate selection at ``y3 < -1.2``: ``TailMass_pred / _oracle / _obs`` (mean
  predicted, oracle and observed fraction below the threshold), ``TailMassErr =
  |log(pred / oracle)|``, ``RareAUC`` (ranking true members by the predicted
  ``P(y3 < -1.2)``), ``RareAUCGap = oracle AUC - AUC``;
* ``train_s`` (single thread), ``epochs``, ``eval_s``, ``df`` (learned df).
"""

from __future__ import annotations

import copy
import math
import os
import time
import traceback
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from typing import Any

import numpy as np
import torch
from scipy import stats as sps

from .heads import HEADS, NSF_SAMPLES, DensityModel
from .tasks import TASKS, TaskData, load_task, oracle_quantile

CRPS_SAMPLES = 200
EVAL_ROWS = 8000  # rows for the draw-based metrics (NLL uses every test row)
#: Per-task caps: sampling the 16-dimensional autoregressive flow costs ~0.2 s per row.
EVAL_ROWS_BY_TASK = {"mt_scm20d": 1000}
SMOKE_EVAL_ROWS = 1000
EVAL_CHUNK = 2048


@dataclass
class TrainConfig:
    lr: float = 1e-3
    df_lr: float = 1e-2
    batch_size: int = 256
    max_epochs: int = 300
    patience: int = 20
    val_fraction: float = 0.15
    clip: float = 5.0


SMOKE_TRAIN = TrainConfig(max_epochs=6, patience=3)

#: Lower-is-better metrics compared between heads (``CovErr*`` are |coverage - nominal|).
COMPARE_METRICS: tuple[str, ...] = (
    "NLL",
    "CRPS",
    "ES",
    "CovErr68",
    "CovErr95",
    "TailErr",
    "PIT_KS",
    "MAE",
    "NLL_rare",
    "AbsCovGap95_rare",
    "AbsBiasGap_rare",
    "CRPS_rare",
    "TailMassErr",
    "RareAUCGap",
)

#: Head pairs reported in the verdict tables: (challenger, baseline).
PAIRS: tuple[tuple[str, str], ...] = (
    ("t5_full_K1", "gauss_full_K1"),
    ("t5_full_K3", "gauss_full_K3"),
    ("tlearn_full_K1", "gauss_full_K1"),
    ("tlearn_full_K3", "gauss_full_K3"),
    ("t5_full_K3", "gauss_diag_K3"),
    ("best_t", "best_gauss"),
    ("best_t", "nsf"),
)


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def fit(
    model: DensityModel, x: torch.Tensor, y: torch.Tensor, cfg: TrainConfig, seed: int
) -> dict[str, Any]:
    """Adam + early stopping on a validation carve; restores the best weights."""
    gen = torch.Generator().manual_seed(seed)
    n = len(x)
    n_val = max(1, int(round(cfg.val_fraction * n)))
    perm = torch.randperm(n, generator=gen)
    va, tr = perm[:n_val], perm[n_val:]
    df_params = model.df_parameters()
    df_ids = {id(p) for p in df_params}
    groups: list[dict[str, Any]] = [
        {"params": [p for p in model.parameters() if id(p) not in df_ids], "lr": cfg.lr}
    ]
    if df_params:
        groups.append({"params": df_params, "lr": cfg.df_lr})
    opt = torch.optim.Adam(groups)
    best, best_state, best_epoch, bad, epoch = math.inf, None, 0, 0, 0
    diverged = False
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        for idx in tr[torch.randperm(len(tr), generator=gen)].split(cfg.batch_size):
            loss = -model.log_prob(x[idx], y[idx]).mean()
            if not torch.isfinite(loss):
                diverged = True
                break
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
        if diverged:
            break
        model.eval()
        with torch.no_grad():
            val = float(
                -torch.cat([model.log_prob(x[i], y[i]) for i in va.split(EVAL_CHUNK)]).mean()
            )
        if val < best - 1e-4:
            best, best_epoch, bad = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return {"epochs": epoch, "best_epoch": best_epoch, "val_nll_std": best, "diverged": diverged}


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def _pit_ks(pit: np.ndarray) -> float:
    """Mean over columns of the KS distance of ``pit [N, P]`` from U(0, 1)."""
    n = pit.shape[0]
    srt = np.sort(pit, axis=0)
    hi = np.arange(1, n + 1)[:, None] / n
    lo = np.arange(0, n)[:, None] / n
    return float(np.maximum(hi - srt, srt - lo).max(axis=0).mean())


def _nmad(r: np.ndarray) -> np.ndarray:
    return 1.4826 * np.median(np.abs(r - np.median(r, axis=0)), axis=0)


def eval_rows(data: TaskData, n_eval: int) -> np.ndarray:
    """Test rows for the sampling metrics: the first ``n_eval`` (iid) plus every subset row."""
    rows = np.arange(min(n_eval, len(data.y_test)))
    for mask in data.subsets.values():
        if mask.sum() < len(mask) / 2:  # small subsets (e.g. rare) in full
            rows = np.union1d(rows, np.flatnonzero(mask))
    return rows


def predict(
    model: DensityModel,
    data: TaskData,
    mean: np.ndarray,
    std: np.ndarray,
    seed: int,
    rows: np.ndarray,
) -> dict[str, np.ndarray]:
    """Log densities on every test row; draws-based scores, medians and PIT on ``rows``."""
    from torchregress.metrics import crps_from_samples, energy_score

    torch.manual_seed(seed + 7919)
    s_t = torch.from_numpy(std.astype(np.float32))
    m_t = torch.from_numpy(mean.astype(np.float32))
    log_jac = float(np.log(std).sum())

    def tensors(idx: np.ndarray | slice) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(data.x_test[idx])
        y = torch.from_numpy(((data.y_test[idx] - mean) / std).astype(np.float32))
        return x, y

    lp, crps, es, med, pit, tail_cdf = [], [], [], [], [], []
    oracle = data.tail_oracle
    j = data.tail_coord
    with torch.no_grad():
        x_all, y_all = tensors(slice(None))
        for x, y in zip(x_all.split(EVAL_CHUNK), y_all.split(EVAL_CHUNK), strict=True):
            lp.append(model.log_prob(x, y).double().numpy() - log_jac)
        x_sel, y_sel = tensors(rows)
        for x, y in zip(x_sel.split(EVAL_CHUNK), y_sel.split(EVAL_CHUNK), strict=True):
            at = None
            if oracle is not None and j is not None:
                at = torch.zeros_like(y)
                at[:, j] = float((oracle.threshold - mean[j]) / std[j])
            draws, median, p, cdf_at = model.draws_median_pit(x, y, CRPS_SAMPLES, at)
            if cdf_at is not None and j is not None:
                tail_cdf.append(cdf_at[:, j].double().numpy())
            draws = draws * s_t + m_t  # [S, B, P]
            y_orig = y * s_t + m_t
            crps.append(np.asarray(crps_from_samples(draws, y_orig, reduction="none")))
            es.append(np.asarray(energy_score(draws, y_orig, reduction="none")))
            med.append((median * s_t + m_t).double().numpy())
            pit.append(p.double().numpy())
    return {
        "logp": np.concatenate(lp),  # all test rows
        "rows": rows,
        "crps": np.concatenate(crps).astype(np.float64),  # [R, P]
        "es": np.concatenate(es).astype(np.float64),  # [R]
        "median": np.concatenate(med),  # [R, P]
        "pit": np.concatenate(pit),  # [R, P]
        "tail_cdf": np.concatenate(tail_cdf) if tail_cdf else np.zeros(0),  # [R] F_j(threshold)
    }


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    """ROC AUC (Mann-Whitney, ties averaged)."""
    from scipy.stats import rankdata

    pos = label.astype(bool)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    ranks = rankdata(score)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _coverage(pit: np.ndarray, level: float) -> float:
    """Coverage of the central ``level`` interval from PIT values (exact for continuous CDFs)."""
    lo = 0.5 * (1.0 - level)
    return float(np.mean((pit >= lo) & (pit <= 1.0 - lo)))


def metrics(data: TaskData, pred: dict[str, np.ndarray], n_eval: int) -> dict[str, float | None]:
    rows = pred["rows"]
    pooled = rows < n_eval
    y = data.y_test[rows]
    pit, resid = pred["pit"], pred["median"] - y
    out: dict[str, float | None] = {
        "NLL": float(-pred["logp"].mean()),
        "CRPS": float(pred["crps"][pooled].mean()),
        "ES": float(pred["es"][pooled].mean()),
        "Cov68": _coverage(pit[pooled], 0.68),
        "Cov95": _coverage(pit[pooled], 0.95),
        "Cov99": _coverage(pit[pooled], 0.99),
        "PIT_KS": _pit_ks(pit[pooled]),
        "MAE": float(np.abs(resid[pooled]).mean()),
        "NMAD": float(_nmad(resid[pooled]).mean()),
        "NonFiniteLogp": float(np.mean(~np.isfinite(pred["logp"]))),
        "n_eval_rows": float(pooled.sum()),
    }
    out["CovErr68"] = abs(float(out["Cov68"] or 0.0) - 0.68)
    out["CovErr95"] = abs(float(out["Cov95"] or 0.0) - 0.95)
    out["TailRatio"] = (1.0 - float(out["Cov99"] or 0.0)) / 0.01
    out["TailErr"] = abs(float(out["TailRatio"]) - 1.0)
    if data.oracle_logp is not None:
        out["NLL_oracle"] = float(-data.oracle_logp.mean())
        out["NLL_excess"] = float(out["NLL"]) - out["NLL_oracle"]
    j = data.tail_coord
    for name, mask_all in data.subsets.items():
        if not np.any(mask_all):
            continue
        out[f"N_{name}"] = float(mask_all.sum())
        out[f"NLL_{name}"] = float(-pred["logp"][mask_all].mean())
        if data.oracle_logp is not None:
            out[f"NLL_excess_{name}"] = float(-pred["logp"][mask_all].mean()) + float(
                data.oracle_logp[mask_all].mean()
            )
        sub = mask_all[rows]
        if j is not None and np.any(sub):
            cov95 = _coverage(pit[sub, j], 0.95)
            bias = float(resid[sub, j].mean())
            out[f"Cov68_{name}"] = _coverage(pit[sub, j], 0.68)
            out[f"Cov95_{name}"] = cov95
            out[f"CovErr95_{name}"] = abs(cov95 - 0.95)
            out[f"Bias_{name}"] = bias
            out[f"AbsBias_{name}"] = abs(bias)
            out[f"CRPS_{name}"] = float(pred["crps"][sub, j].mean())
    oracle = data.tail_oracle
    if oracle is not None and j is not None and "rare" in data.subsets and len(pred["tail_cdf"]):
        # Information limit: the oracle's own coverage / median bias on the rare rows (the rare
        # population is only partly predictable from x, so even the true density misses it).
        x_sel = data.x_test[rows].astype(np.float64)
        rare = data.subsets["rare"][rows]
        f_or = oracle.cdf(x_sel, y[:, j])
        med_or = oracle_quantile(oracle.cdf, x_sel, 0.5)
        cov95_or = _coverage(f_or[rare], 0.95)
        bias_or = float((med_or - y[:, j])[rare].mean())
        out["Cov68_rare_oracle"] = _coverage(f_or[rare], 0.68)
        out["Cov95_rare_oracle"] = cov95_or
        out["Bias_rare_oracle"] = bias_or
        cov95_model = _coverage(pit[rare, j], 0.95)
        out["AbsCovGap95_rare"] = abs(cov95_model - cov95_or)
        out["AbsBiasGap_rare"] = abs(float(resid[rare, j].mean()) - bias_or)
        # Candidate selection at y_j < threshold: expected count and ranking of true members.
        thr_or = oracle.cdf(x_sel, np.full(len(rows), oracle.threshold))
        tail_pred = pred["tail_cdf"]
        mass_pred, mass_or = float(tail_pred[pooled].mean()), float(thr_or[pooled].mean())
        out["TailMass_pred"] = mass_pred
        out["TailMass_oracle"] = mass_or
        out["TailMass_obs"] = float((y[pooled, j] < oracle.threshold).mean())
        out["TailMassRatio"] = mass_pred / max(mass_or, 1e-12)
        out["TailMassErr"] = abs(math.log(max(mass_pred, 1e-12) / max(mass_or, 1e-12)))
        auc, auc_or = _auc(tail_pred, rare), _auc(thr_or, rare)
        out["RareAUC"] = auc
        out["RareAUC_oracle"] = auc_or
        out["RareAUCGap"] = auc_or - auc
    return out


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Job:
    task: str
    head: str
    seed: int
    smoke: bool = False


def run_job(job: Job, cfg: TrainConfig | None = None, threads: int = 1) -> dict[str, Any]:
    """Train and evaluate one ``(task, head, seed)``; never raises (error rows instead)."""
    torch.set_num_threads(threads)
    cfg = cfg or (SMOKE_TRAIN if job.smoke else TrainConfig())
    row: dict[str, Any] = {
        "Method": job.head,
        "Dataset": job.task,
        "Suite": "student_t_mixture",
        "Library": "torchregress",
        "Device": "cpu",
        "SyntheticFallback": False,
        "SourceURL": "",
        "seed": job.seed,
        "family": HEADS[job.head].family,
        "Notes": "",
    }
    try:
        data = load_task(job.task, job.seed, smoke=job.smoke)
        row["SourceURL"] = data.source_url
        row["n_train"], row["n_test"] = len(data.y_train), len(data.y_test)
        mean, std = data.y_train.mean(0), data.y_train.std(0)
        std = np.where(std > 0, std, 1.0)
        y_std = torch.from_numpy(((data.y_train - mean) / std).astype(np.float32))
        x = torch.from_numpy(data.x_train)
        torch.manual_seed(1000 * job.seed + sum(map(ord, job.head)))
        model = DensityModel(HEADS[job.head], x.shape[1], data.n_targets, y_std)
        row["n_params"] = sum(p.numel() for p in model.parameters())
        t0 = time.perf_counter()
        info = fit(model, x, y_std, cfg, seed=job.seed)
        row["train_s"] = time.perf_counter() - t0
        row.update(info)
        row["s_per_epoch"] = row["train_s"] / max(1, info["epochs"])
        row["df"] = model.df_value()
        row["tail_bound"] = model.tail_bound
        row["quantile_method"] = model.quantile_method
        t0 = time.perf_counter()
        n_eval = SMOKE_EVAL_ROWS if job.smoke else EVAL_ROWS_BY_TASK.get(job.task, EVAL_ROWS)
        pred = predict(model, data, mean, std, job.seed, eval_rows(data, n_eval))
        row["eval_s"] = time.perf_counter() - t0
        row.update(metrics(data, pred, n_eval))
        if info["diverged"]:
            row["Notes"] = "diverged (non-finite training loss); best weights before divergence"
        if row.get("NonFiniteLogp", 0.0):
            row["Notes"] = (
                row["Notes"] + "; " if row["Notes"] else ""
            ) + "non-finite test log density"
    except Exception as exc:  # noqa: BLE001 - one failed job must not kill the campaign
        row["Notes"] = f"ERROR: {type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc(limit=5)
    return row


def plan_jobs(
    tasks: Sequence[str], heads: Sequence[str], seeds: Sequence[int], smoke: bool
) -> list[Job]:
    unknown = [t for t in tasks if t not in TASKS] + [h for h in heads if h not in HEADS]
    if unknown:
        raise KeyError(f"unknown task/head: {unknown}")
    # Slow jobs first so the pool drains evenly.
    order = sorted(tasks, key=lambda t: (TASKS[t].n_targets, t == "rare_tail"), reverse=True)
    head_order = sorted(heads, key=lambda h: HEADS[h].kind != "nsf")  # flows are the slowest
    return [Job(t, h, s, smoke) for t in order for h in head_order for s in seeds]


def run_jobs(jobs: Sequence[Job], workers: int = 1, log: bool = True) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    start = time.perf_counter()
    if workers <= 1:
        for i, job in enumerate(jobs):
            rows.append(run_job(job))
            if log:
                _log(i + 1, len(jobs), rows[-1], start)
        return rows
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(run_job, job) for job in jobs]
        for i, fut in enumerate(as_completed(futures)):
            rows.append(fut.result())
            if log:
                _log(i + 1, len(jobs), rows[-1], start)
    key = {(j.task, j.head, j.seed): i for i, j in enumerate(jobs)}
    rows.sort(key=lambda r: key[(r["Dataset"], r["Method"], r["seed"])])
    return rows


def _log(i: int, n: int, row: dict[str, Any], start: float) -> None:
    nll = row.get("NLL")
    msg = f"NLL={nll:.4f}" if isinstance(nll, float) else row.get("Notes", "")
    print(
        f"[{i}/{n} {time.perf_counter() - start:7.1f}s] {row['Dataset']:16s} {row['Method']:15s} "
        f"seed={row['seed']} {msg} train={row.get('train_s', 0):.1f}s epochs={row.get('epochs', '-')}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return float(v)
    return None


def _ok(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if not str(r.get("Notes", "")).startswith("ERROR")]


def summarize(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean and std over seeds per ``(task, head)`` for every numeric metric."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in _ok(rows):
        groups.setdefault((r["Dataset"], r["Method"]), []).append(r)
    out = []
    for (task, head), rs in groups.items():
        entry: dict[str, Any] = {"task": task, "head": head, "n_seeds": len(rs)}
        keys = sorted({k for r in rs for k, v in r.items() if _num(v) is not None and k != "seed"})
        for k in keys:
            vals = np.array([_num(r.get(k)) for r in rs if _num(r.get(k)) is not None], dtype=float)
            if vals.size:
                entry[k] = float(vals.mean())
                entry[k + "_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        out.append(entry)
    return out


@dataclass
class PairedDiff:
    task: str
    metric: str
    a: str
    b: str
    n: int
    diff: float  # mean(a - b); negative: a better (all metrics are lower-is-better)
    se: float
    ci95: float  # half-width, Student-t with n-1 dof
    verdict: str  # "a" | "b" | "noise" | "n/a"


def paired(rows: Sequence[dict[str, Any]], task: str, metric: str, a: str, b: str) -> PairedDiff:
    """Paired (same seed = same data) difference ``a - b`` with a 95 % t-interval."""
    by: dict[tuple[str, int], float] = {}
    for r in _ok(rows):
        v = _num(r.get(metric))
        if r["Dataset"] == task and v is not None:
            by[(r["Method"], r["seed"])] = v
    seeds = sorted({s for (_, s) in by})
    d = np.array(
        [by[(a, s)] - by[(b, s)] for s in seeds if (a, s) in by and (b, s) in by], dtype=float
    )
    if d.size < 2:
        return PairedDiff(
            task,
            metric,
            a,
            b,
            int(d.size),
            float(d.mean()) if d.size else math.nan,
            math.nan,
            math.nan,
            "n/a",
        )
    se = float(d.std(ddof=1) / math.sqrt(d.size))
    half = float(sps.t.ppf(0.975, d.size - 1) * se)
    mean = float(d.mean())
    verdict = "noise" if abs(mean) <= half else ("a" if mean < 0 else "b")
    return PairedDiff(task, metric, a, b, int(d.size), mean, se, half, verdict)


def best_head(
    summary: Sequence[dict[str, Any]], task: str, families: Sequence[str], metric: str = "NLL"
) -> str | None:
    cands = [
        s
        for s in summary
        if s["task"] == task and _family(s["head"]) in families and s.get(metric) is not None
    ]
    return min(cands, key=lambda s: s[metric])["head"] if cands else None


def _family(head: str) -> str:
    return HEADS[head].family if head in HEADS else ""


def comparisons(
    rows: Sequence[dict[str, Any]], summary: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Paired comparisons for :data:`PAIRS` on every task and :data:`COMPARE_METRICS`."""
    out = []
    tasks = sorted(
        {s["task"] for s in summary}, key=lambda t: list(TASKS).index(t) if t in TASKS else 99
    )
    for task in tasks:
        aliases = {
            "best_t": best_head(summary, task, ("t_fixed", "t_learn")),
            "best_gauss": best_head(summary, task, ("gauss_full", "gauss_diag")),
        }
        heads = {s["head"] for s in summary if s["task"] == task}
        for a_alias, b_alias in PAIRS:
            a = aliases.get(a_alias, a_alias)
            b = aliases.get(b_alias, b_alias)
            if a is None or b is None or a not in heads or b not in heads:
                continue
            for metric in COMPARE_METRICS:
                pd = paired(rows, task, metric, a, b)
                if pd.n == 0:
                    continue
                entry = asdict(pd)
                entry["pair"] = f"{a_alias} vs {b_alias}"
                out.append(entry)
    return out


def noise_flags(
    rows: Sequence[dict[str, Any]], summary: Sequence[dict[str, Any]], metric: str = "NLL"
) -> dict[str, dict[str, str]]:
    """Per task: ``head -> "best" | "tie" | "worse"`` (paired 95 % test against the best head)."""
    flags: dict[str, dict[str, str]] = {}
    for task in sorted({s["task"] for s in summary}):
        cands = [s for s in summary if s["task"] == task and s.get(metric) is not None]
        if not cands:
            continue
        best = min(cands, key=lambda s: s[metric])["head"]
        flags[task] = {}
        for s in cands:
            if s["head"] == best:
                flags[task][s["head"]] = "best"
                continue
            pd = paired(rows, task, metric, s["head"], best)
            flags[task][s["head"]] = "tie" if pd.verdict in ("noise", "n/a") else "worse"
    return flags


def run_stats(
    *,
    tasks: Sequence[str],
    heads: Sequence[str],
    seeds: Sequence[int],
    smoke: bool,
    workers: int | None = None,
) -> dict[str, Any]:
    workers = workers or min(4, os.cpu_count() or 1)
    jobs = plan_jobs(tasks, heads, seeds, smoke)
    t0 = time.perf_counter()
    rows = run_jobs(jobs, workers=workers)
    wall = time.perf_counter() - t0
    summary = summarize(rows)
    cfg = SMOKE_TRAIN if smoke else TrainConfig()
    return {
        "rows": rows,
        "summary": summary,
        "comparisons": comparisons(rows, summary),
        "noise_flags": {m: noise_flags(rows, summary, m) for m in ("NLL", "CRPS", "CovErr95")},
        "config": {
            "tasks": list(tasks),
            "heads": list(heads),
            "seeds": list(seeds),
            "smoke": smoke,
            "workers": workers,
            "threads_per_job": 1,
            "train": asdict(cfg),
            "crps_samples": CRPS_SAMPLES,
            "eval_rows": SMOKE_EVAL_ROWS if smoke else EVAL_ROWS,
            "eval_rows_by_task": {} if smoke else EVAL_ROWS_BY_TASK,
            "nsf_draws": NSF_SAMPLES,
            "task_descriptions": {t: TASKS[t].description for t in tasks},
            "task_families": {t: TASKS[t].family for t in tasks},
        },
        "wall_s": wall,
        "aggregate": {
            "n_total": len(rows),
            "n_error": sum(str(r.get("Notes", "")).startswith("ERROR") for r in rows),
        },
    }

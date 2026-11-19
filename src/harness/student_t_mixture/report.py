"""Markdown report for the Student-t mixture benchmark (parity, performance, statistics).

Everything, including the verdict sentences, is generated from the JSON
artifacts by fixed rules (paired 95 % t-intervals over seeds), so re-rendering
an artifact reproduces the report exactly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from .heads import HEADS
from .parity import summarize_by_op
from .stats import noise_flags as _noise_flags

PERF_COLUMNS: tuple[str, ...] = (
    "obs",
    "obs_loop",
    "logp_t",
    "logp_prec_t",
    "logp_gauss",
    "logp_torchdist",
    "logp_loop",
    "cond",
    "cond_loop",
    "quant",
    "quant_bisect",
)

MAIN_METRICS: tuple[tuple[str, str, str], ...] = (
    ("NLL", "NLL", "{:.3f}"),
    ("NLL_excess", "excess NLL", "{:.3f}"),
    ("CRPS", "CRPS", "{:.4f}"),
    ("ES", "ES", "{:.4f}"),
    ("Cov68", "cov68", "{:.3f}"),
    ("Cov95", "cov95", "{:.3f}"),
    ("TailRatio", "tail x", "{:.2f}"),
    ("PIT_KS", "PIT KS", "{:.3f}"),
    ("MAE", "MAE", "{:.4f}"),
    ("NMAD", "NMAD", "{:.4f}"),
    ("s_per_epoch", "s/epoch", "{:.2f}"),
    ("epochs", "epochs", "{:.0f}"),
)

RARE_METRICS: tuple[tuple[str, str, str], ...] = (
    ("NLL_rare", "NLL rare", "{:.3f}"),
    ("NLL_excess_rare", "excess rare", "{:.3f}"),
    ("Cov68_rare", "cov68 rare", "{:.3f}"),
    ("Cov95_rare", "cov95 rare", "{:.3f}"),
    ("Bias_rare", "bias rare", "{:+.3f}"),
    ("CRPS_rare", "CRPS rare", "{:.3f}"),
    ("TailMassRatio", "tail mass / oracle", "{:.3f}"),
    ("RareAUC", "rare AUC", "{:.3f}"),
    ("Cov95_main", "cov95 main", "{:.3f}"),
    ("Bias_main", "bias main", "{:+.4f}"),
)

#: Oracle reference values (an extra row of the rare-tail table): metric -> oracle key or literal.
RARE_ORACLE: dict[str, str] = {
    "NLL_excess_rare": "=0",
    "Cov68_rare": "Cov68_rare_oracle",
    "Cov95_rare": "Cov95_rare_oracle",
    "Bias_rare": "Bias_rare_oracle",
    "TailMassRatio": "=1",
    "RareAUC": "RareAUC_oracle",
}


def _fmt(v: Any, spec: str = "{:.3g}") -> str:
    if v is None:
        return "—"
    if isinstance(v, str):
        return v
    if isinstance(v, float) and not math.isfinite(v):
        return "inf" if v > 0 else ("-inf" if v < 0 else "nan")
    return spec.format(v)


def _e(v: Any) -> str:
    if isinstance(v, str):
        return v
    if v is None:
        return "—"
    return "0" if v == 0 else f"{float(v):.1e}"


def _table(
    header: Sequence[str], rows: Sequence[Sequence[str]], align: str | None = None
) -> list[str]:
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------


def provenance_section(prov: dict[str, Any] | None) -> list[str]:
    if not prov:
        return []
    tr, hn = prov.get("torchregress_git") or {}, prov.get("harness_git") or {}
    v = prov.get("versions", {})

    def sha(g: dict[str, Any]) -> str:
        c = g.get("commit") or "?"
        return f"`{c[:10]}` ({g.get('branch')}{', dirty' if g.get('dirty') else ''})"

    return [
        "## Provenance",
        "",
        f"- torchregress {v.get('torchregress')} at {sha(tr)}; harness at {sha(hn)}",
        f"- {prov.get('cpu_model')} ({prov.get('cpu_count')} logical CPUs), {prov.get('platform')}",
        f"- Python {prov.get('python')}, torch {v.get('torch')}, numpy {v.get('numpy')}, scipy {v.get('scipy')}, zuko {v.get('zuko')}",
        f"- generated {prov.get('timestamp')}",
        "",
    ]


def parity_section(parity: dict[str, Any]) -> list[str]:
    rows = parity["rows"]
    summ = parity["summary"]
    out = [
        "## 1. Parity against external software",
        "",
        f"{summ['n_cases']} deterministic float64 cases (unless marked float32), "
        f"**{summ['n_cases'] - summ['n_failed']} passed, {summ['n_failed']} failed**. "
        "Scaled error is `|a - b| / max(1, |b|)` except where the operation defines its own "
        "(quantiles: `|dx| / (|x| + sigma_bar)`, or the backward error `|F(x) - q|` where the forward "
        "error is conditioning-limited; Gaussian limit: `|error| x df`).",
        "",
    ]
    table = []
    for g in sorted(summarize_by_op(rows), key=lambda g: (g["op"], g["form"])):
        table.append(
            [
                g["op"],
                g["form"],
                str(g["n_cases"]),
                str(g["n_failed"]),
                _e(g["max_abs_err"]),
                _e(g["max_rel_err"]),
                _e(g["max_scaled_err"]),
                _e(g["tol"]),
                g["reference"],
            ]
        )
    out += _table(
        [
            "operation",
            "form",
            "cases",
            "failed",
            "max abs",
            "max rel",
            "max scaled",
            "tol",
            "reference",
        ],
        table,
        "llrrrrrrl",
    )
    mp = [r for r in rows if r["op"] == "log_prob_mpmath"]
    if mp:
        worst_tr = max(float(r["max_abs_err"]) for r in mp)
        sci = {r["df"]: r["extra"]["scipy_max_abs_err_vs_mpmath"] for r in mp}
        out += [
            "",
            f"Large `df` (mpmath referee, 50 digits): torchregress max abs error {_e(worst_tr)} for "
            "df in {1e3, 1e6, 1e8, 1e12}; scipy `multivariate_t` on the same points: "
            + ", ".join(
                f"df={k}: {_e(v)}" for k, v in sorted(sci.items(), key=lambda kv: float(kv[0]))
            )
            + " (its `gammaln` difference cancels). The scipy large-df cases therefore use a 1e-8 tolerance.",
        ]
    q = [
        r for r in rows if r["op"] == "marginal_quantile" and r["extra"].get("n_forward_above_tol")
    ]
    if q:
        fwd = max(float(r["max_scaled_err"]) for r in q)
        back = max(float(r["extra"]["max_backward_abs_upper"]) for r in q)
        out += [
            "",
            f"Quantiles: {len(q)} cases have forward errors above 1e-10 (max {_e(fwd)}), all at the upper "
            f"level q = 1 - 1e-6 with df <= 1 or separated modes. Their backward error |F(x) - q| is at most "
            f"{_e(back)} (one or two ulp of F): the solver works on F, which resolves 1 - q only to "
            "~eps / (1 - q). Solving the upper half on the survival function would remove this; it is a "
            "precision limit, not a bug.",
        ]
    failed = summ.get("failed") or []
    if failed:
        out += ["", "**Failed cases:** " + ", ".join(f"`{c}`" for c in failed)]
    return out + [""]


def perf_section(perfs: Sequence[dict[str, Any]]) -> list[str]:
    out = ["## 2. Performance", ""]
    for perf in perfs:
        dev = perf.get("device", "cpu")
        if perf.get("status") != "ok":
            out += [f"**{dev}:** skipped — {perf.get('reason', 'unavailable')}.", ""]
            continue
        prov = perf.get("provenance", {})
        hw = prov.get("gpu_name") if dev.startswith("cuda") else prov.get("cpu_model")
        out += [
            f"### {dev} ({hw}, {perf.get('threads')} threads, {perf.get('dtype')}, df = {perf.get('df'):g}; "
            f"grid wall time {perf.get('wall_s', 0):.0f} s)",
            "",
            "Speed-up = baseline time / torchregress time over the grid (geometric mean, min, max):",
            "",
        ]
        out += _table(
            ["torchregress op", "baseline", "configs", "geomean", "min", "max"],
            [
                [
                    s["op"],
                    s["baseline"],
                    str(s["n"]),
                    f"{s['geomean']:.2f}x",
                    f"{s['min']:.2f}x",
                    f"{s['max']:.2f}x",
                ]
                for s in perf.get("speedups", [])
            ],
            "llrrrr",
        )
        out += [
            "",
            "`logp_t vs logp_gauss` is the cost of Student-t over Gaussian components in the same code "
            "(Gaussian time / t time: < 1 means the t is slower). Seconds per call (fwd+bwd for `obs*`, `logp*`; no grad for "
            "`cond*`, `quant*`):",
            "",
        ]
        cols = [c for c in PERF_COLUMNS if any(c in r for r in perf["rows"])]
        table = []
        for r in perf["rows"]:
            table.append(
                [str(r["B"]), str(r["K"]), str(r["P"]), str(r["D"])]
                + [_fmt(r.get(c), "{:.4f}") if c in r else "" for c in cols]
            )
        out += _table(["B", "K", "P", "D", *cols], table, "rrrr" + "r" * len(cols))
        diffs = [r["quant_bisect_maxdiff"] for r in perf["rows"] if "quant_bisect_maxdiff" in r]
        if diffs:
            out += [
                "",
                f"Exact quantiles vs 60-step bisection: max |difference| {_e(max(diffs))} (float32 inputs).",
            ]
        out.append("")
    return out


def _summary_index(summary: Sequence[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(s["task"], s["head"]): s for s in summary}


def _cell(entry: dict[str, Any] | None, key: str, spec: str, flag: str = "") -> str:
    if entry is None or entry.get(key) is None:
        return "—"
    v = _fmt(entry[key], spec)
    std = entry.get(key + "_std")
    if std and entry.get("n_seeds", 1) > 1 and key not in ("epochs",):
        v += " ± " + _fmt(std, spec).lstrip("+")
    if flag == "best":
        v = f"**{v}**"
    elif flag == "tie":
        v = f"*{v}*"
    return v


def stats_section(st: dict[str, Any]) -> list[str]:
    cfg = st["config"]
    summary = st["summary"]
    rows = st["rows"]
    idx = _summary_index(summary)
    flags = st.get("noise_flags") or {
        m: _noise_flags(rows, summary, m) for m in ("NLL", "CRPS", "CovErr95")
    }
    tr = cfg["train"]
    out = [
        "## 3. Statistical comparison of density heads",
        "",
        f"Same MLP trunk (in → 128 → 128, SiLU) for every head; {len(cfg['seeds'])} seeds "
        f"({', '.join(map(str, cfg['seeds']))}), each seed a fresh data draw (synthetic) or split (real) and "
        f"initialisation, shared by all heads (paired design). Adam lr {tr['lr']:g} (learnable df: "
        f"{tr['df_lr']:g}), batch {tr['batch_size']}, early stopping on a {tr['val_fraction']:.0%} validation "
        f"carve (patience {tr['patience']}, max {tr['max_epochs']} epochs), one CPU thread per job. "
        f"Mixture heads use the exact `StudentTMixture` median and marginal CDF (PIT, coverage); the NSF "
        f"uses {cfg.get('nsf_draws', '?')} draws per row for those and for CRPS/ES; mixtures use "
        f"{cfg['crps_samples']} draws for CRPS/ES. Draw-based metrics use the first {cfg.get('eval_rows')} test "
        f"rows ({', '.join(f'{k}: {v}' for k, v in cfg.get('eval_rows_by_task', {}).items()) or 'all tasks'}) "
        "plus every rare-subset row; NLL uses all test rows. "
        f"Total wall time {st.get('wall_s', 0) / 60:.1f} min "
        f"({cfg['workers']} workers); {st['aggregate']['n_error']} failed jobs.",
        "",
        "Values are mean ± std over seeds. **Bold**: best head on NLL / CRPS / |cov95 - 0.95|; *italic*: "
        "not distinguishable from the best by a paired 95 % t-test over seeds. `excess NLL` is NLL minus "
        "the oracle (true conditional density) NLL; `tail x` is the observed fraction outside the central "
        "99 % interval divided by 0.01 (1 = calibrated extreme tails).",
        "",
    ]
    heads = [h for h in cfg["heads"]]
    for task in cfg["tasks"]:
        ents = [idx.get((task, h)) for h in heads]
        if not any(ents):
            continue
        family = cfg.get("task_families", {}).get(task, "")
        desc = cfg.get("task_descriptions", {}).get(task, "")
        any_row = next(r for r in rows if r["Dataset"] == task)
        out += [
            f"### {task} — {family}",
            "",
            f"{desc}; n_train = {any_row.get('n_train')}, n_test = {any_row.get('n_test')}.",
        ]
        oracle = next(
            (e.get("NLL_oracle") for e in ents if e and e.get("NLL_oracle") is not None), None
        )
        if oracle is not None:
            out[-1] += f" Oracle NLL {oracle:.3f}."
        out.append("")
        metrics = [m for m in MAIN_METRICS if any(e and e.get(m[0]) is not None for e in ents)]
        table = []
        for h, e in zip(heads, ents, strict=True):
            if e is None:
                continue
            cells = [
                h
                + (f" (df→{e['df']:.1f})" if e.get("df") is not None and HEADS[h].learn_df else "")
            ]
            for key, _, spec in metrics:
                flag = ""
                if key in ("NLL", "CRPS"):
                    flag = flags.get(key, {}).get(task, {}).get(h, "")
                if key == "Cov95":
                    flag = flags.get("CovErr95", {}).get(task, {}).get(h, "")
                cells.append(_cell(e, key, spec, flag))
            table.append(cells)
        out += _table(["head", *[m[1] for m in metrics]], table)
        rare = [m for m in RARE_METRICS if any(e and e.get(m[0]) is not None for e in ents)]
        if rare:
            out += [
                "",
                "Rare-tail subset (true membership) and main population, tail coordinate:",
                "",
            ]
            table = [
                [h] + [_cell(e, k, s) for k, _, s in rare]
                for h, e in zip(heads, ents, strict=True)
                if e
            ]
            ref = next((e for e in ents if e and e.get("Cov95_rare_oracle") is not None), None)
            if ref is not None:
                cells = ["**oracle** (true density)"]
                for k, _, spec in rare:
                    key = RARE_ORACLE.get(k, "")
                    cells.append(
                        key[1:] if key.startswith("=") else (_cell(ref, key, spec) if key else "")
                    )
                table.append(cells)
            out += _table(["head", *[m[1] for m in rare]], table)
            if ref is not None:
                out += [
                    "",
                    "Rare membership is only partly predictable from x (prevalence 0.02-8.6 %), so even the "
                    "true density centres rare rows on the main population: the oracle row is the attainable "
                    "coverage and bias. `tail mass / oracle` is the mean predicted P([Fe/H] < -1.2) over the "
                    "oracle's (1 = the expected number of metal-poor candidates is right); `rare AUC` ranks "
                    "the true rare members by the predicted P([Fe/H] < -1.2). Observed fraction below -1.2: "
                    f"{ref.get('TailMass_obs', math.nan):.4f}; oracle expectation "
                    f"{ref.get('TailMass_oracle', math.nan):.4f}.",
                ]
            n_rare = next((e.get("N_rare") for e in ents if e and e.get("N_rare")), None)
            if n_rare:
                out += ["", f"{n_rare:.0f} rare test rows per seed."]
        out.append("")
    return out


def _verdict_word(v: str, a: str, b: str) -> str:
    return {"a": f"{a} better", "b": f"{b} better", "noise": "within noise", "n/a": "n/a"}[v]


def comparison_section(st: dict[str, Any]) -> list[str]:
    comps = st["comparisons"]
    out = [
        "### Paired comparisons",
        "",
        "Δ = challenger − baseline, mean over seeds ± 95 % t half-width (paired by seed; all metrics "
        "lower-is-better, so Δ < 0 favours the challenger). `best_t` / `best_gauss` are the Student-t / "
        "Gaussian heads with the lowest mean NLL on that task.",
        "",
    ]
    metrics = (
        "NLL",
        "CRPS",
        "CovErr95",
        "TailErr",
        "NLL_rare",
        "AbsCovGap95_rare",
        "TailMassErr",
        "RareAUCGap",
    )
    pairs = list(dict.fromkeys(c["pair"] for c in comps))
    for pair in pairs:
        sub = [c for c in comps if c["pair"] == pair]
        tasks = list(dict.fromkeys(c["task"] for c in sub))
        present = [m for m in metrics if any(c["metric"] == m for c in sub)]
        table = []
        for task in tasks:
            cells = [task]
            names = ""
            for m in present:
                c = next((c for c in sub if c["task"] == task and c["metric"] == m), None)
                if c is None:
                    cells.append("")
                    continue
                names = f"{c['a']} vs {c['b']}"
                mark = {"a": " ✓", "b": " ✗", "noise": " ~", "n/a": ""}[c["verdict"]]
                cells.append(f"{c['diff']:+.4f} ± {_fmt(c['ci95'], '{:.4f}')}{mark}")
            cells.insert(1, names)
            table.append(cells)
        out += [f"**{pair}** (✓ challenger better, ✗ baseline better, ~ within seed noise)", ""]
        out += _table(
            ["task", "heads", *[f"Δ{m}" for m in present]], table, "ll" + "r" * len(present)
        )
        out.append("")
    return out


def _count(
    comps: Sequence[dict[str, Any]], pair: str, metric: str, tasks: Sequence[str]
) -> dict[str, list[str]]:
    res: dict[str, list[str]] = {"a": [], "b": [], "noise": [], "n/a": []}
    for c in comps:
        if c["pair"] == pair and c["metric"] == metric and c["task"] in tasks:
            res[c["verdict"]].append(c["task"])
    return res


def verdict_section(st: dict[str, Any], perfs: Sequence[dict[str, Any]]) -> list[str]:
    comps = st["comparisons"]
    tasks = st["config"]["tasks"]
    summary = st["summary"]
    out = ["## Verdict", ""]

    def line(
        pair: str, metric: str, label: str, names: tuple[str, str] = ("Student-t", "Gaussian")
    ) -> str:
        c = _count(comps, pair, metric, tasks)
        parts = []
        if c["a"]:
            parts.append(f"**{names[0]} better** on {', '.join(c['a'])}")
        if c["b"]:
            parts.append(f"**{names[1]} better** on {', '.join(c['b'])}")
        if c["noise"]:
            parts.append(f"within seed noise on {', '.join(c['noise'])}")
        return f"- {label} ({metric}): " + ("; ".join(parts) if parts else "no data") + "."

    out += ["**Q1. Does a Student-t mixture beat Gaussian mixtures?**", ""]
    out.append(line("best_t vs best_gauss", "NLL", "best Student-t vs best Gaussian head"))
    out.append(line("best_t vs best_gauss", "CRPS", "best Student-t vs best Gaussian head"))
    out.append(line("best_t vs best_gauss", "CovErr95", "best Student-t vs best Gaussian head"))
    out.append(line("t5_full_K3 vs gauss_full_K3", "NLL", "t (df 5) vs Gaussian, full, K=3"))
    out.append(
        line("tlearn_full_K3 vs gauss_full_K3", "NLL", "t (learned df) vs Gaussian, full, K=3")
    )
    out.append(line("t5_full_K1 vs gauss_full_K1", "NLL", "t (df 5) vs Gaussian, full, K=1"))
    out.append(
        line("t5_full_K3 vs gauss_diag_K3", "NLL", "t (df 5, full) vs Gaussian diagonal, K=3")
    )
    out += ["", "**Q2. Rare tail (metal-poor analogue).**", ""]
    if "rare_tail" in tasks:
        for pair in ("best_t vs best_gauss", "best_t vs nsf", "t5_full_K3 vs gauss_full_K3"):
            for m in (
                "NLL_rare",
                "AbsCovGap95_rare",
                "AbsBiasGap_rare",
                "TailMassErr",
                "RareAUCGap",
            ):
                c = next(
                    (
                        c
                        for c in comps
                        if c["pair"] == pair and c["metric"] == m and c["task"] == "rare_tail"
                    ),
                    None,
                )
                if c:
                    out.append(
                        f"- {c['a']} vs {c['b']}, {m}: Δ {c['diff']:+.4f} ± {_fmt(c['ci95'], '{:.4f}')} → "
                        f"{_verdict_word(c['verdict'], c['a'], c['b'])}."
                    )
    else:
        out.append("- rare_tail task not run.")
    out += ["", "**Q3. Against the normalizing flow (NSF).**", ""]
    out.append(line("best_t vs nsf", "NLL", "best Student-t vs NSF", ("Student-t", "NSF")))
    out.append(line("best_t vs nsf", "CRPS", "best Student-t vs NSF", ("Student-t", "NSF")))
    out.append(line("best_t vs nsf", "CovErr95", "best Student-t vs NSF", ("Student-t", "NSF")))
    out += ["", "**Q4. Cost.**", ""]

    def _ratio_line(
        key: str, label: str, challenger: str = "t5_full", base: str = "gauss_full"
    ) -> None:
        ratios = []
        for task in tasks:
            for k in (1, 3):
                t = next(
                    (s for s in summary if s["task"] == task and s["head"] == f"{challenger}_K{k}"),
                    None,
                )
                g = next(
                    (s for s in summary if s["task"] == task and s["head"] == f"{base}_K{k}"), None
                )
                if t and g and t.get(key) and g.get(key):
                    ratios.append(t[key] / g[key])
        if ratios:
            gm = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
            out.append(
                f"- {label}, {challenger} / {base} (same K): geometric mean {gm:.2f}x "
                f"(range {min(ratios):.2f}-{max(ratios):.2f}x over {len(ratios)} task/K pairs, single thread)."
            )

    _ratio_line("s_per_epoch", "Training time per epoch")
    _ratio_line("train_s", "Total training time to early stopping")
    _ratio_line("train_s", "Total training time to early stopping", "tlearn_full")
    nsf = [s for s in summary if s["head"] == "nsf" and s.get("s_per_epoch")]
    g3 = {s["task"]: s for s in summary if s["head"] == "gauss_full_K3" and s.get("s_per_epoch")}
    nsf_r = [s["s_per_epoch"] / g3[s["task"]]["s_per_epoch"] for s in nsf if s["task"] in g3]
    if nsf_r:
        gm = math.exp(sum(math.log(r) for r in nsf_r) / len(nsf_r))
        out.append(
            f"- NSF / gauss_full_K3 time per epoch: geometric mean {gm:.1f}x (plus sequential sampling at evaluation)."
        )
    for perf in perfs:
        if perf.get("status") == "ok":
            s = next(
                (
                    s
                    for s in perf["speedups"]
                    if s["op"] == "logp_t" and s["baseline"] == "logp_gauss"
                ),
                None,
            )
            if s:
                out.append(
                    f"- `log_prob` fwd+bwd on {perf['device']}: df = 5 runs at {s['geomean']:.2f}x the speed of "
                    f"Gaussian components (Gaussian time / t time, geomean; {s['min']:.2f}-{s['max']:.2f}x) in the same implementation."
                )
    dfs = [
        (s["task"], s["head"], s["df"], s.get("df_std", 0.0))
        for s in summary
        if s.get("df") is not None and HEADS.get(s["head"]) and HEADS[s["head"]].learn_df
    ]
    if dfs:
        out.append(
            "- Learned df (mean ± std over seeds): "
            + "; ".join(f"{t}/{h.split('_')[-1]}: {d:.1f} ± {sd:.1f}" for t, h, d, sd in dfs)
            + "."
        )
    return out + [""]


def render(
    *,
    parity: dict[str, Any] | None,
    perfs: Sequence[dict[str, Any]],
    stats: dict[str, Any] | None,
    title: str = "StudentTMixture battle test",
    narrative: Sequence[str] = (),
) -> str:
    prov = None
    for art in (stats, parity, *perfs):
        if art and art.get("provenance"):
            prov = art["provenance"]
            break
    lines = [f"# {title}", ""]
    lines += [
        "Generated by `tools/student_t_mixture_bench.py` from the JSON artifacts next to this file. "
        "Question: does a mixture of multivariate Student-t components (`torchregress.losses.StudentTMixture`, "
        "`MixtureDensityLoss(df=...)`) beat Gaussian mixtures (full and diagonal) and a normalizing flow as a "
        "conditional density head, in particular for a rare tail with noisy labels?",
        "",
    ]
    if narrative:
        lines += list(narrative) + [""]
    if stats:
        lines += verdict_section(stats, perfs)
    lines += provenance_section(prov)
    if parity:
        lines += parity_section(parity)
    if perfs:
        lines += perf_section(perfs)
    if stats:
        lines += stats_section(stats)
        lines += comparison_section(stats)
    lines += [
        "## Reproduce",
        "",
        "```bash",
        "pixi run stmix-smoke   # minutes, CPU: results/latest/student_t_mixture_smoke/",
        "pixi run stmix-full    # full grid, CPU: reports/student_t_mixture/",
        "pixi run -e gpu python tools/student_t_mixture_bench.py perf --device cuda --out reports/student_t_mixture",
        "pixi run python tools/student_t_mixture_bench.py report --out reports/student_t_mixture",
        "```",
        "",
    ]
    return "\n".join(lines)

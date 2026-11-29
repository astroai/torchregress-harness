#!/usr/bin/env python
"""Evaluation-protocol statistics over repeated splits: paired tests, ranks, CD diagrams.

Give the per-seed artifacts of one run (``run_all.py --seed k --vary-split``, one file per
seed and job; a directory is searched for ``*.json``)::

    python tools/protocol_stats.py runs/<tag>/tabular/ --suite joint_regression \\
        --metrics NLL ES VS CRPS --json-out stats.json --md-out stats.md --cd-dir figs/

A re-run of some rows on the same seeds is compared with the original by naming it
``DIR::@after``: its methods get the suffix and pair with the original rows by seed.

For every (dataset, metric) the tool reports each method's mean over splits and its
standard error, and compares every method with the best one (lowest mean) by a paired
test on the per-split scores:

* designs a suite draws afresh from each seed (``SplitSeed == "suite"``) give
  independent splits, so the plain paired t-test applies;
* resampled splits of one dataset (an integer ``SplitSeed`` that changes with the seed)
  share training rows, which makes the plain test anti-conservative; the variance of
  the mean difference is inflated by Nadeau and Bengio's correction,
  ``(1/J + n_test/n_train) s^2`` (Machine Learning 52, 2003), with ``n_test / n_train``
  from the rows' ``NTest`` / ``NTrain`` (else ``--test-train-ratio``);
* a fixed split (the same ``SplitSeed`` for every seed) varies the training seed only;
  the plain paired test is reported and the split mode is marked ``fixed``.

p-values are Holm-adjusted over the methods of one (dataset, metric).  A method is
"not significantly worse" than the best when its adjusted p-value is at least
``--alpha`` (or it is the best).  This is the test unit for repeated splits: a
Diebold-Mariano test on per-observation losses assumes one test set, and the splits
here overlap.

Across datasets, methods present on every selected dataset are ranked per dataset
(rank 1 = best mean, ties averaged); the Friedman test (with the Iman-Davenport F form)
asks whether the mean ranks differ, and the Nemenyi critical difference
``q_alpha sqrt(k (k + 1) / (6 N))`` says which pairs do (Demsar, JMLR 7, 2006).  Since
mean-rank post-hoc tests depend on which other methods are in the comparison, each
method is also compared with the top-ranked one by a Wilcoxon signed-rank test on the
per-dataset means, Holm-adjusted (Benavoli, Corani and Mangili, JMLR 17, 2016).
Critical-difference diagrams are written with ``--cd-dir`` (needs matplotlib).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

DEFAULT_METRICS: tuple[str, ...] = ("NLL", "ES", "VS", "CRPS")
#: Rows that are references or experiments, not competing methods.
DEFAULT_EXCLUDE = r"(^|/)(oracle_truth|check_|recal_)"

Key = tuple[str, str, str]  # suite, dataset, method


@dataclass
class Score:
    seed: int
    value: float
    split_seed: Any
    n_train: int | None
    n_test: int | None


@dataclass
class MethodResult:
    method: str
    n_splits: int
    mean: float
    se: float
    diff_to_best: float = 0.0
    p_raw: float | None = None
    p_holm: float | None = None
    is_best: bool = False
    not_worse: bool = True


@dataclass
class DatasetResult:
    suite: str
    dataset: str
    metric: str
    split_mode: str
    test_train_ratio: float
    best: str
    methods: list[MethodResult] = field(default_factory=list)


@dataclass
class RankResult:
    metric: str
    datasets: list[str]
    methods: list[str]
    mean_ranks: dict[str, float]
    friedman_chi2: float | None
    friedman_p: float | None
    iman_davenport_f: float | None
    iman_davenport_p: float | None
    critical_difference: float | None
    dropped_methods: list[str]
    n_best: dict[str, int]
    n_not_worse: dict[str, int]
    #: Holm-adjusted Wilcoxon signed-rank p-value of each method against the top-ranked
    #: one, paired by dataset (Benavoli, Corani and Mangili, JMLR 17, 2016).
    wilcoxon_vs_top: dict[str, float] = field(default_factory=dict)


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _failed(row: Mapping[str, Any]) -> bool:
    note = str(row.get("Notes", "")).lower()
    return any(tag in note for tag in ("failed:", "skipped:", "error:")) or note.startswith(
        "known-bad:"
    )


def _paths(inputs: Iterable[Path | str]) -> list[tuple[Path, str]]:
    """Files to read, each with the suffix to append to its method names.

    An input ``DIR::@after`` appends ``@after`` to the methods of every file under
    ``DIR``, so a re-run of some rows on the same seeds pairs with the original rows
    (a before/after comparison on identical splits).
    """
    out: list[tuple[Path, str]] = []
    for item in inputs:
        text = str(item)
        path_text, _, suffix = text.partition("::")
        p = Path(path_text)
        files = sorted(p.rglob("*.json")) if p.is_dir() else [p]
        out.extend((f, suffix) for f in files)
    return out


def load_scores(
    paths: Sequence[Path | tuple[Path, str]],
    metrics: Sequence[str],
    suite: str | None = None,
    include: str | None = None,
    exclude: str | None = DEFAULT_EXCLUDE,
) -> dict[str, dict[Key, list[Score]]]:
    """``{metric: {(suite, dataset, method): [Score per seed]}}`` from run artifacts."""
    inc = re.compile(include) if include else None
    exc = re.compile(exclude) if exclude else None
    out: dict[str, dict[Key, list[Score]]] = {m: defaultdict(list) for m in metrics}
    for entry in paths:
        path, suffix = entry if isinstance(entry, tuple) else (entry, "")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, Mapping) or "rows" not in payload:
            continue
        seed = (payload.get("config") or {}).get("seed")
        if seed is None:
            continue
        for row in payload["rows"]:
            if not isinstance(row, Mapping) or "Method" not in row or _failed(row):
                continue
            method = str(row["Method"])
            row_suite = str(row.get("Suite") or method.split("/", 1)[0])
            if suite is not None and row_suite != suite:
                continue
            short = method.split("/", 1)[1] if method.startswith(row_suite + "/") else method
            if inc is not None and not inc.search(short):
                continue
            if exc is not None and exc.search(short):
                continue
            key = (row_suite, str(row.get("Dataset", "?")), short + suffix)
            for metric in metrics:
                value = _finite(row.get(metric))
                if value is None:
                    continue
                out[metric][key].append(
                    Score(
                        seed=int(seed),
                        value=value,
                        split_seed=row.get("SplitSeed"),
                        n_train=_int_or_none(row.get("NTrain")),
                        n_test=_int_or_none(row.get("NTest")),
                    )
                )
    return out


def _int_or_none(value: Any) -> int | None:
    v = _finite(value)
    return None if v is None else int(v)


def split_mode(scores: Iterable[Score]) -> str:
    """``independent`` (suite-drawn designs), ``resampled`` or ``fixed`` splits."""
    seeds = {str(s.split_seed) for s in scores}
    if seeds == {"suite"}:
        return "independent"
    return "resampled" if len(seeds) > 1 else "fixed"


def corrected_paired_test(diffs: Sequence[float], ratio: float) -> float | None:
    """Two-sided p-value of mean(diffs) = 0 with the variance inflated by ``ratio``.

    ``ratio = 0`` is the plain paired t-test; ``ratio = n_test / n_train`` is the
    corrected resampled t-test of Nadeau and Bengio (2003).
    """
    d = np.asarray(diffs, dtype=float)
    j = d.size
    if j < 2:
        return None
    var = float(np.var(d, ddof=1))
    mean = float(d.mean())
    if var == 0.0:
        return 1.0 if mean == 0.0 else 0.0
    t = mean / math.sqrt((1.0 / j + ratio) * var)
    return float(2.0 * stats.t.sf(abs(t), df=j - 1))


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def compare_dataset(
    suite: str,
    dataset: str,
    metric: str,
    by_method: Mapping[str, Sequence[Score]],
    alpha: float = 0.05,
    higher_better: bool = False,
    default_ratio: float = 0.25,
) -> DatasetResult | None:
    """Means, standard errors and paired tests against the best method of one dataset."""
    usable = {m: s for m, s in by_method.items() if len({x.seed for x in s}) >= 2}
    if not usable:
        return None
    sign = -1.0 if higher_better else 1.0
    means = {m: float(np.mean([x.value for x in s])) for m, s in usable.items()}
    best = min(means, key=lambda m: sign * means[m])
    all_scores = [x for s in usable.values() for x in s]
    mode = split_mode(all_scores)
    ratio = 0.0
    if mode == "resampled":
        ratios = [x.n_test / x.n_train for x in all_scores if x.n_test and x.n_train]
        ratio = float(np.median(ratios)) if ratios else default_ratio
    best_by_seed = {x.seed: x.value for x in usable[best]}
    results: list[MethodResult] = []
    raw: list[float] = []
    tested: list[MethodResult] = []
    for method, scores in sorted(usable.items(), key=lambda kv: sign * means[kv[0]]):
        values = [x.value for x in scores]
        res = MethodResult(
            method=method,
            n_splits=len(values),
            mean=means[method],
            se=float(np.std(values, ddof=1) / math.sqrt(len(values))),
            diff_to_best=means[method] - means[best],
            is_best=method == best,
        )
        if method != best:
            diffs = [x.value - best_by_seed[x.seed] for x in scores if x.seed in best_by_seed]
            p = corrected_paired_test(diffs, ratio)
            if p is not None:
                res.p_raw = p
                raw.append(p)
                tested.append(res)
        results.append(res)
    for res, p_adj in zip(tested, holm(raw), strict=True):
        res.p_holm = p_adj
        res.not_worse = p_adj >= alpha
    return DatasetResult(suite, dataset, metric, mode, ratio, best, results)


def nemenyi_q(k: int, alpha: float = 0.05) -> float:
    """Critical value of the Nemenyi test: the studentized range at infinite df over sqrt 2."""
    return float(stats.studentized_range.ppf(1.0 - alpha, k, 1e6) / math.sqrt(2.0))


def rank_methods(
    metric: str,
    results: Sequence[DatasetResult],
    alpha: float = 0.05,
    higher_better: bool = False,
) -> RankResult | None:
    """Friedman test and Nemenyi critical difference over datasets (complete block)."""
    if not results:
        return None
    present = [{m.method for m in r.methods} for r in results]
    every = set.intersection(*present)
    dropped = sorted(set.union(*present) - every)
    methods = sorted(every)
    datasets = [r.dataset for r in results]
    n_best = {m: sum(r.best == m for r in results) for m in methods}
    n_not_worse = {
        m: sum(any(x.method == m and x.not_worse for x in r.methods) for r in results)
        for m in methods
    }
    k, n = len(methods), len(results)
    if k < 2:
        return RankResult(
            metric,
            datasets,
            methods,
            {m: 1.0 for m in methods},
            None,
            None,
            None,
            None,
            None,
            dropped,
            n_best,
            n_not_worse,
        )
    sign = -1.0 if higher_better else 1.0
    matrix = np.array(
        [
            [sign * next(x.mean for x in r.methods if x.method == m) for m in methods]
            for r in results
        ]
    )
    ranks = np.vstack([stats.rankdata(row) for row in matrix])
    mean_ranks = ranks.mean(axis=0)
    chi2 = p_chi2 = f = p_f = cd = None
    if n >= 2 and k >= 3:
        chi2 = float(12.0 * n / (k * (k + 1)) * (np.sum(mean_ranks**2) - k * (k + 1) ** 2 / 4.0))
        p_chi2 = float(stats.chi2.sf(chi2, k - 1))
        denom = n * (k - 1) - chi2
        if denom > 0:
            f = float((n - 1) * chi2 / denom)
            p_f = float(stats.f.sf(f, k - 1, (k - 1) * (n - 1)))
        else:
            f, p_f = math.inf, 0.0
    if n >= 2:
        cd = nemenyi_q(k, alpha) * math.sqrt(k * (k + 1) / (6.0 * n))
    wilcoxon: dict[str, float] = {}
    top = int(np.argmin(mean_ranks))
    others = [j for j in range(k) if j != top]
    raw: list[float] = []
    for j in others:
        diffs = matrix[:, j] - matrix[:, top]
        if np.all(diffs == 0):
            raw.append(1.0)
        else:
            raw.append(float(stats.wilcoxon(diffs, zero_method="zsplit").pvalue))
    for j, p_adj in zip(others, holm(raw) if raw else [], strict=True):
        wilcoxon[methods[j]] = p_adj
    return RankResult(
        metric=metric,
        datasets=datasets,
        methods=methods,
        mean_ranks={m: float(r) for m, r in zip(methods, mean_ranks, strict=True)},
        friedman_chi2=chi2,
        friedman_p=p_chi2,
        iman_davenport_f=f,
        iman_davenport_p=p_f,
        critical_difference=cd,
        dropped_methods=dropped,
        n_best=n_best,
        n_not_worse=n_not_worse,
        wilcoxon_vs_top=wilcoxon,
    )


def cliques(mean_ranks: Mapping[str, float], cd: float) -> list[list[str]]:
    """Maximal groups of methods whose mean ranks are within ``cd`` of each other."""
    ordered = sorted(mean_ranks, key=lambda m: mean_ranks[m])
    groups: list[list[str]] = []
    for i, first in enumerate(ordered):
        group = [m for m in ordered[i:] if mean_ranks[m] - mean_ranks[first] < cd]
        if len(group) > 1 and not any(set(group) <= set(g) for g in groups):
            groups.append(group)
    return groups


def plot_cd(rank: RankResult, path: Path) -> Path:
    """Critical-difference diagram (Demsar 2006): bars join methods the test cannot tell apart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mr = rank.mean_ranks
    ordered = sorted(mr, key=lambda m: mr[m])
    k = len(ordered)
    half = (k + 1) // 2
    cd = rank.critical_difference
    groups = cliques(mr, cd) if cd is not None else []
    # Layout in inches, y up, the rank axis at y = 0: CD bar, tick labels, axis,
    # clique bars, then one label row per method on each side.
    row, bar = 0.22, 0.08
    first_row = -0.2 - bar * len(groups)
    bottom = first_row - row * (half - 1) - 0.15
    top = 0.6 if cd is not None else 0.3
    fig, ax = plt.subplots(figsize=(8.0, top - bottom))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(bottom, top)
    ax.axis("off")
    ax.plot([1, k], [0, 0], color="black", lw=1)
    for r in range(1, k + 1):
        ax.plot([r, r], [0, 0.05], color="black", lw=1)
        ax.text(r, 0.08, str(r), ha="center", va="bottom", fontsize=8)
    if cd is not None:
        ax.plot([1, 1 + cd], [0.42, 0.42], color="black", lw=1.5)
        for x in (1, 1 + cd):
            ax.plot([x, x], [0.39, 0.45], color="black", lw=1)
        ax.text(1 + cd / 2, 0.47, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7)
    for j, group in enumerate(groups):
        y = -0.12 - bar * j
        ax.plot([mr[group[0]] - 0.05, mr[group[-1]] + 0.05], [y, y], color="black", lw=2.5)
    for i, m in enumerate(ordered):
        left = i < half
        y = first_row - row * (i if left else k - 1 - i)
        x_text = 0.55 if left else k + 0.45
        ax.plot([mr[m], mr[m], x_text], [0, y, y], color="black", lw=0.7)
        ax.text(
            x_text - 0.05 if left else x_text + 0.05,
            y,
            f"{m} ({mr[m]:.2f})",
            ha="right" if left else "left",
            va="center",
            fontsize=7,
        )
    title = f"{rank.metric}: {len(rank.datasets)} datasets"
    if rank.friedman_p is not None:
        title += f", Friedman p = {rank.friedman_p:.2g}"
    ax.set_title(title, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path


def _fmt(x: float | None, digits: int = 4) -> str:
    if x is None:
        return "-"
    if not math.isfinite(x):
        return str(x)
    return f"{x:.{digits}g}"


def render_markdown(
    per_dataset: Sequence[DatasetResult], ranks: Sequence[RankResult], alpha: float
) -> str:
    lines = [
        "# Protocol statistics",
        "",
        f"Paired tests against the best method of each (dataset, metric), Holm-adjusted, "
        f"alpha = {alpha:g}; resampled splits use the Nadeau-Bengio correction.  "
        "'not worse' counts datasets where a method is best or not significantly worse.",
        "",
    ]
    for rank in ranks:
        lines += [f"## {rank.metric}", ""]
        lines.append(
            f"{len(rank.datasets)} datasets ({', '.join(rank.datasets)}), {len(rank.methods)} "
            f"methods; Friedman chi2 = {_fmt(rank.friedman_chi2)} (p = {_fmt(rank.friedman_p, 2)}), "
            f"Iman-Davenport F = {_fmt(rank.iman_davenport_f)} (p = {_fmt(rank.iman_davenport_p, 2)}), "
            f"Nemenyi CD = {_fmt(rank.critical_difference, 3)}."
        )
        if rank.dropped_methods:
            lines.append(f"Not on every dataset, so not ranked: {', '.join(rank.dropped_methods)}.")
        lines += [
            "",
            "| Method | Mean rank | Best on | Not worse on | Wilcoxon-Holm p vs top |",
            "|:--|--:|--:|--:|--:|",
        ]
        for m in sorted(rank.methods, key=lambda m: rank.mean_ranks[m]):
            lines.append(
                f"| {m} | {rank.mean_ranks[m]:.2f} | {rank.n_best[m]} | "
                f"{rank.n_not_worse[m]} / {len(rank.datasets)} | "
                f"{_fmt(rank.wilcoxon_vs_top.get(m), 2)} |"
            )
        lines.append("")
        for res in (r for r in per_dataset if r.metric == rank.metric):
            lines += [
                f"### {rank.metric} on {res.dataset} ({res.split_mode} splits"
                + (
                    f", n_test/n_train = {res.test_train_ratio:.2f}"
                    if res.split_mode == "resampled"
                    else ""
                )
                + ")",
                "",
                "| Method | Splits | Mean | SE | Diff. to best | Holm p |",
                "|:--|--:|--:|--:|--:|--:|",
            ]
            for m in res.methods:
                name = f"**{m.method}**" if m.is_best else m.method
                mark = "" if m.not_worse else " *"
                lines.append(
                    f"| {name} | {m.n_splits} | {_fmt(m.mean)} | {_fmt(m.se, 2)} | "
                    f"{_fmt(m.diff_to_best, 3)} | {_fmt(m.p_holm, 2)}{mark} |"
                )
            lines.append("")
    lines.append("`*`: significantly worse than the best method on that dataset.")
    return "\n".join(lines) + "\n"


def analyse(
    scores: Mapping[str, Mapping[Key, Sequence[Score]]],
    alpha: float = 0.05,
    higher_better: Sequence[str] = (),
    default_ratio: float = 0.25,
    datasets: Sequence[str] | None = None,
) -> tuple[list[DatasetResult], list[RankResult]]:
    per_dataset: list[DatasetResult] = []
    ranks: list[RankResult] = []
    for metric, by_key in scores.items():
        grouped: dict[tuple[str, str], dict[str, Sequence[Score]]] = defaultdict(dict)
        for (suite, dataset, method), s in by_key.items():
            if datasets is None or dataset in datasets:
                grouped[(suite, dataset)][method] = s
        metric_results = [
            r
            for (suite, dataset), by_method in sorted(grouped.items())
            if (
                r := compare_dataset(
                    suite, dataset, metric, by_method, alpha, metric in higher_better, default_ratio
                )
            )
            is not None
        ]
        per_dataset.extend(metric_results)
        rank = rank_methods(metric, metric_results, alpha, metric in higher_better)
        if rank is not None:
            ranks.append(rank)
    return per_dataset, ranks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "inputs",
        nargs="+",
        help="run JSON files or directories; DIR::suffix appends suffix to that run's methods",
    )
    parser.add_argument("--suite", default=None, help="only rows of this suite")
    parser.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    parser.add_argument("--higher-better", nargs="*", default=[], help="metrics to maximise")
    parser.add_argument("--datasets", nargs="*", default=None, help="restrict to these datasets")
    parser.add_argument("--include", default=None, help="regex on method names to keep")
    parser.add_argument("--exclude", default=DEFAULT_EXCLUDE, help="regex on method names to drop")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--test-train-ratio",
        type=float,
        default=0.25,
        help="n_test / n_train for resampled splits whose rows lack NTest / NTrain",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--cd-dir", type=Path, default=None, help="write CD diagrams here")
    args = parser.parse_args(argv)

    scores = load_scores(_paths(args.inputs), args.metrics, args.suite, args.include, args.exclude)
    per_dataset, ranks = analyse(
        scores, args.alpha, args.higher_better, args.test_train_ratio, args.datasets
    )
    if not per_dataset:
        print("No (dataset, metric) with at least two splits per method.", file=sys.stderr)
        return 1
    markdown = render_markdown(per_dataset, ranks, args.alpha)
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(markdown, encoding="utf-8")
    else:
        print(markdown)
    figures: list[str] = []
    if args.cd_dir is not None:
        for rank in ranks:
            if rank.critical_difference is not None:
                figures.append(str(plot_cd(rank, args.cd_dir / f"cd_{rank.metric}.png")))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "artifact": "protocol_stats",
            "alpha": args.alpha,
            "metrics": args.metrics,
            "per_dataset": [asdict(r) for r in per_dataset],
            "ranks": [asdict(r) for r in ranks],
            "figures": figures,
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Paired effect of a change: per (suite, dataset, method), after - before over shared seeds.

    python tools/paired_change.py BEFORE_DIR AFTER_DIR [--methods M ...] [--metrics NLL ES ...]

Each directory holds per-seed artifacts named ``<suite>__<dataset>__seed<k>.json``
(``run_all.py --seed k --vary-split``); rows pair by (suite, dataset, method, k). For each
metric the table gives the mean paired difference (negative = the change helped), its
standard error and a two-sided t-test p-value. Suite-drawn designs (``SplitSeed ==
"suite"``) have independent splits; resampled splits of one data set get Nadeau and
Bengio's variance correction ``(1/J + n_test/n_train) s^2`` (``NTest`` from the row, else
a quarter of ``NTrain``). Unlike ``protocol_stats.py``, which ranks every method against
the best, this isolates one change and keeps runs with missing seeds paired.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from scipy import stats

Key = tuple[str, str, str]


def load(directory: Path) -> dict[Key, dict[int, dict[str, Any]]]:
    out: dict[Key, dict[int, dict[str, Any]]] = defaultdict(dict)
    for path in sorted(directory.glob("*.json")):
        seed = int(path.stem.rsplit("__seed", 1)[1])
        for row in json.loads(path.read_text())["rows"]:
            out[(row["Suite"], row["Dataset"], row["Method"].split("/")[-1])][seed] = row
    return out


def cell(before: dict[int, dict], after: dict[int, dict], seeds: list[int], metric: str) -> str:
    diffs = []
    for s in seeds:
        x, y = before[s].get(metric), after[s].get(metric)
        if x is not None and y is not None and math.isfinite(x) and math.isfinite(y):
            diffs.append(y - x)
    n = len(diffs)
    if n < 2:
        return "-"
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    row = before[seeds[0]]
    ratio = 0.0
    if row.get("SplitSeed") != "suite" and row.get("NTrain"):
        ratio = (row.get("NTest") or 0.25 * row["NTrain"]) / row["NTrain"]
    se = math.sqrt((1 / n + ratio) * var)
    if se == 0:
        return "identical" if mean == 0 else f"{mean:+.3g} (constant)"
    p = 2 * stats.t.sf(abs(mean / se), n - 1)
    return f"{mean:+.3g} ± {se:.2g} (p {p:.2g}){' *' if p < 0.05 else ''}"


def table(before_dir: Path, after_dir: Path, methods: set[str] | None, metrics: list[str]) -> str:
    before, after = load(before_dir), load(after_dir)
    lines = [
        "| Suite | Data set | Method | Splits | " + " | ".join(metrics) + " |",
        "|:--|:--|:--|--:|" + "--:|" * len(metrics),
    ]
    for key in sorted(after):
        if (methods and key[2] not in methods) or key not in before:
            continue
        seeds = sorted(set(before[key]) & set(after[key]))
        if len(seeds) < 2:
            continue
        cells = [cell(before[key], after[key], seeds, m) for m in metrics]
        if all(c == "-" for c in cells):
            continue
        lines.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {len(seeds)} | " + " | ".join(cells) + " |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--metrics", nargs="+", default=["NLL", "ES", "VS", "CRPS"])
    args = parser.parse_args()
    print(table(args.before, args.after, set(args.methods or []) or None, args.metrics))


if __name__ == "__main__":
    main()

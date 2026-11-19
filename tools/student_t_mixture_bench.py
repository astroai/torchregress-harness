#!/usr/bin/env python
"""Battle-test torchregress's ``StudentTMixture`` / Student-t ``MixtureDensityLoss``.

Parts (each writes a JSON artifact into ``--out``; ``report`` renders ``REPORT.md``
from whatever artifacts are there):

* ``parity``: exact parity vs scipy / torch.distributions / mpmath (exit 1 on failure);
* ``perf``: timing grid vs naive loops and torch.distributions (``--device cuda`` in
  the ``gpu`` pixi env; recorded as skipped when CUDA is unavailable);
* ``stats``: density heads on synthetic and real tasks over several seeds;
* ``report``: Markdown report; ``all`` runs parity, perf, stats, report.

Usage::

    pixi run stmix-smoke   # all --smoke --out results/latest/student_t_mixture_smoke
    pixi run stmix-full    # all --out reports/student_t_mixture
    pixi run -e gpu python tools/student_t_mixture_bench.py perf --device cuda --out reports/student_t_mixture
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from harness.student_t_mixture import provenance
from harness.student_t_mixture.heads import HEADS
from harness.student_t_mixture.tasks import TASKS

SMOKE_TASKS = ("heavy_t", "rare_tail", "mt_jura")
SMOKE_SEEDS = (0, 1)
FULL_SEEDS = (0, 1, 2, 3, 4)
NARRATIVE = "interpretation.md"


def _clean(obj: Any) -> Any:
    """JSON-safe copy: non-finite floats become strings."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return "inf" if obj > 0 else ("-inf" if obj < 0 else "nan")
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def _restore(obj: Any) -> Any:
    if isinstance(obj, str) and obj in ("inf", "-inf", "nan"):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _restore(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_restore(v) for v in obj]
    return obj


def write(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(payload), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}", flush=True)
    return path


def read(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return _restore(json.loads(path.read_text(encoding="utf-8")))


def run_parity(args: argparse.Namespace) -> int:
    from harness.student_t_mixture.parity import run_parity as _run

    out = _run(smoke=args.smoke)
    out["artifact"] = "student_t_mixture_parity"
    out["provenance"] = provenance.collect("cpu")
    write(args.out / "parity.json", out)
    s = out["summary"]
    print(f"parity: {s['n_cases'] - s['n_failed']}/{s['n_cases']} passed", flush=True)
    for case in s["failed"]:
        print(f"  FAILED {case}", file=sys.stderr)
    return 1 if s["n_failed"] else 0


def run_perf(args: argparse.Namespace) -> int:
    import torch

    from harness.student_t_mixture.perf import run_perf as _run

    if args.threads:
        torch.set_num_threads(args.threads)
    out = _run(smoke=args.smoke, device=args.device, repeats=args.repeats)
    out["artifact"] = "student_t_mixture_perf"
    out["provenance"] = provenance.collect(args.device)
    write(args.out / f"perf_{args.device.split(':')[0]}.json", out)
    return 0


def run_stats(args: argparse.Namespace) -> int:
    from harness.student_t_mixture.stats import run_stats as _run

    tasks = args.tasks or (list(SMOKE_TASKS) if args.smoke else list(TASKS))
    heads = args.heads or list(HEADS)
    seeds = (
        args.seeds if args.seeds is not None else list(SMOKE_SEEDS if args.smoke else FULL_SEEDS)
    )
    out = _run(tasks=tasks, heads=heads, seeds=seeds, smoke=args.smoke, workers=args.workers)
    out["artifact"] = "student_t_mixture_stats"
    out["provenance"] = provenance.collect("cpu")
    write(args.out / "stats.json", out)
    return 1 if out["aggregate"]["n_error"] else 0


def run_report(args: argparse.Namespace) -> int:
    from harness.student_t_mixture.report import render

    perfs = [p for p in (read(f) for f in sorted(args.out.glob("perf_*.json"))) if p]
    narrative_path = args.out / NARRATIVE
    narrative = (
        narrative_path.read_text(encoding="utf-8").splitlines() if narrative_path.exists() else []
    )
    text = render(
        parity=read(args.out / "parity.json"),
        perfs=perfs,
        stats=read(args.out / "stats.json"),
        title="StudentTMixture battle test" + (" (smoke)" if args.smoke else ""),
        narrative=narrative,
    )
    path = args.out / "REPORT.md"
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=["parity", "perf", "stats", "report", "all"])
    parser.add_argument(
        "--smoke", action="store_true", help="small grid / data / epochs (minutes on CPU)"
    )
    parser.add_argument("--out", type=Path, default=None, help="artifact directory")
    parser.add_argument("--device", default="cpu", help="perf device (cpu or cuda)")
    parser.add_argument(
        "--threads", type=int, default=0, help="torch threads for perf (0: default)"
    )
    parser.add_argument("--repeats", type=int, default=3, help="perf repeats (best of)")
    parser.add_argument("--workers", type=int, default=None, help="stats worker processes")
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=None)
    parser.add_argument("--heads", nargs="+", choices=list(HEADS), default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = Path(
            "results/latest/student_t_mixture_smoke" if args.smoke else "reports/student_t_mixture"
        )
    steps = {"parity": run_parity, "perf": run_perf, "stats": run_stats, "report": run_report}
    if args.part != "all":
        return steps[args.part](args)
    status = 0
    for name in ("parity", "perf", "stats", "report"):
        status |= steps[name](args)
    return status


if __name__ == "__main__":
    raise SystemExit(main())

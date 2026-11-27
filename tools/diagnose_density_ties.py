#!/usr/bin/env python3
"""Diagnostic: how much of a density-parity NLL ranking is decided by repeated target values?

A real target column often has atoms: a censoring cap (``california_housing`` at
500,001 dollars), rounding (river flows in ``mt_rf1``).  A continuous density can
gain log likelihood without bound on a value it has seen before, so on such a set the
test NLL partly measures how sharply a model spikes on the repeated values.  This
tool separates the two for the ``density_parity`` suite.

Raw condition: the suite as released, with the per-row test log densities split by
whether the test target repeats a training target value exactly (per coordinate), and,
for one target, by whether it sits at the largest training value (the cap).

Dequantised condition: Gaussian noise of ``--noise`` training standard deviations is
added to the train and test targets (the same noise for every method).  The noisy
target has a bounded density, so no method can win by spiking.

Prints one ``ATOMS`` JSON line per dataset (distinct values and the share of the most
frequent value per target) and one ``RESULT`` JSON line per (condition, method).

Run (CANFAR job; needs sbi for the ``sbi_*`` rows):
    PYTHONPATH=src:. python tools/diagnose_density_ties.py california_housing mt_rf1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[1]

DEFAULT_METHODS = ("torchregress_JointRegressor", "sbi_NSF", "sbi_zuko_NSF", "torchregress_NSF")
DEFAULT_DATASETS = ("california_housing", "mt_rf1")
NOISE_SEED = 12345


def _load(name: str) -> dict[str, Any]:
    """``load_dataset`` with retries: OpenML answers "not found" when it is overloaded."""
    from harness.datasets import load_dataset

    last: Exception | None = None
    for attempt in range(5):
        try:
            return dict(load_dataset(name))
        except Exception as exc:  # transient download errors of any type
            last = exc
            print(f"load {name}, attempt {attempt + 1}: {exc}", flush=True)
            time.sleep(60)
    raise SystemExit(f"cannot load {name}: {last}")


def _two_d(y: Any) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float32)
    return arr[:, None] if arr.ndim == 1 else arr


def _standardised(y_train: np.ndarray) -> np.ndarray:
    """Training targets as ``DensityParitySuite.run`` standardises them (same float ops)."""
    return (y_train - y_train.mean(0)) / (y_train.std(0) + 1e-8)


def _atoms(name: str, y_train: np.ndarray) -> dict[str, Any]:
    targets = []
    for j in range(y_train.shape[1]):
        values, counts = np.unique(y_train[:, j], return_counts=True)
        targets.append(
            {
                "target": j,
                "n_train": int(len(y_train)),
                "n_unique": int(len(values)),
                "top_atom_share": float(counts.max() / len(y_train)),
            }
        )
    return {"dataset": name, "targets": targets}


def _summarise(
    rows: list[dict[str, Any]],
    captured: list[tuple[np.ndarray, np.ndarray]],
    y_train_std: np.ndarray,
    condition: str,
) -> list[dict[str, Any]]:
    ok = [r for r in rows if not str(r.get("Notes", "")).startswith("failed")]
    if len(ok) != len(captured):
        raise RuntimeError(f"{len(ok)} scored rows but {len(captured)} captured log densities")
    out = []
    for row, (y_test, log_prob) in zip(ok, captured, strict=True):
        tied = np.stack(
            [np.isin(y_test[:, j], y_train_std[:, j]) for j in range(y_test.shape[1])], axis=1
        )
        n_tied = tied.sum(axis=1)
        any_tie = n_tied > 0
        rec: dict[str, Any] = {
            "condition": condition,
            "method": str(row["Method"]).split("/")[-1],
            "NLL": float(-log_prob.mean()),
            "n_test": int(len(log_prob)),
            "share_rows_with_tie": float(any_tie.mean()),
            "mean_tied_coords": float(n_tied.mean()),
            "NLL_tied_rows": float(-log_prob[any_tie].mean()) if any_tie.any() else None,
            "NLL_untied_rows": float(-log_prob[~any_tie].mean()) if (~any_tie).any() else None,
            "NLL_by_n_tied": {
                int(k): [int((n_tied == k).sum()), float(-log_prob[n_tied == k].mean())]
                for k in np.unique(n_tied)
            },
            "ES": row.get("ES"),
            "train_s": row.get("train_s"),
            "notes": row.get("Notes"),
        }
        if y_test.shape[1] == 1:
            at_cap = y_test[:, 0] == y_train_std[:, 0].max()
            rec["share_at_cap"] = float(at_cap.mean())
            rec["NLL_at_cap"] = float(-log_prob[at_cap].mean()) if at_cap.any() else None
            rec["NLL_below_cap"] = float(-log_prob[~at_cap].mean())
        out.append(rec)
        print("RESULT " + json.dumps(rec), flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("datasets", nargs="*", default=list(DEFAULT_DATASETS))
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--noise", type=float, default=0.02, help="in training standard deviations")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    if str(_REPO) not in sys.path:
        sys.path[:0] = [str(_REPO), str(_REPO / "src")]
    import suites.tabular.density_parity as dp

    from harness.runners import HarnessConfig

    captured: list[tuple[np.ndarray, np.ndarray]] = []
    original_scores = dp._scores

    def spy(y: np.ndarray, samples: np.ndarray, lp_true: np.ndarray, lp_samples: Any) -> Any:
        captured.append((np.asarray(y).copy(), np.asarray(lp_true).copy()))
        return original_scores(y, samples, lp_true, lp_samples)

    class _Suite(dp.DensityParitySuite):
        def methods(self) -> list[str]:
            return methods

    setattr(dp, "_scores", spy)
    try:
        cfg = HarnessConfig(seed=args.seed, epochs=60)
        suite = _Suite()
        for name in args.datasets:
            splits = _load(name)
            y_train, y_test = _two_d(splits["y_train"]), _two_d(splits["y_test"])
            print("ATOMS " + json.dumps(_atoms(name, y_train)), flush=True)

            rows = suite.run(name, cfg, splits=dict(splits))
            _summarise(rows, captured, _standardised(y_train), f"{name} raw")
            captured.clear()

            rng = np.random.default_rng(NOISE_SEED)
            scale = args.noise * y_train.std(0)
            noisy = dict(splits)
            noisy["y_train"] = (y_train + scale * rng.standard_normal(y_train.shape)).astype(
                np.float32
            )
            noisy["y_test"] = (y_test + scale * rng.standard_normal(y_test.shape)).astype(
                np.float32
            )
            rows = suite.run(name, cfg, splits=noisy)
            _summarise(
                rows,
                captured,
                _standardised(noisy["y_train"]),
                f"{name} dequantised sd={args.noise}",
            )
            captured.clear()
    finally:
        setattr(dp, "_scores", original_scores)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""``tools/protocol_stats.py``: repeated-split paired tests, Friedman ranks, critical differences."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from tools.protocol_stats import (
    DatasetResult,
    MethodResult,
    analyse,
    cliques,
    corrected_paired_test,
    holm,
    load_scores,
    main,
    nemenyi_q,
    rank_methods,
)

# Demsar (2006), Table 5(a): critical values of the two-tailed Nemenyi test, alpha = 0.05.
DEMSAR_Q05 = {
    2: 1.960,
    3: 2.343,
    4: 2.569,
    5: 2.728,
    6: 2.850,
    7: 2.949,
    8: 3.031,
    9: 3.102,
    10: 3.164,
}


@pytest.mark.parametrize("k", sorted(DEMSAR_Q05))
def test_nemenyi_critical_values_match_demsar(k: int) -> None:
    assert nemenyi_q(k, 0.05) == pytest.approx(DEMSAR_Q05[k], abs=2e-3)


def test_plain_paired_test_matches_scipy_and_correction_is_conservative() -> None:
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.0, 1.0, 10), rng.normal(0.3, 1.0, 10)
    p_plain = corrected_paired_test(b - a, ratio=0.0)
    assert p_plain == pytest.approx(stats.ttest_rel(b, a).pvalue, rel=1e-10)
    p_corr = corrected_paired_test(b - a, ratio=0.25)
    assert p_corr is not None and p_plain is not None and p_corr > p_plain
    d = b - a
    t = d.mean() / math.sqrt((1 / 10 + 0.25) * d.var(ddof=1))
    assert p_corr == pytest.approx(2 * stats.t.sf(abs(t), 9), rel=1e-10)
    assert corrected_paired_test([0.1], 0.0) is None


def test_holm_adjustment() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == pytest.approx([0.5])


def _result(dataset: str, means: dict[str, float]) -> DatasetResult:
    best = min(means, key=lambda m: means[m])
    methods = [
        MethodResult(m, 10, v, 0.01, v - means[best], is_best=m == best, not_worse=m == best)
        for m, v in means.items()
    ]
    return DatasetResult("s", dataset, "NLL", "independent", 0.0, best, methods)


def test_friedman_statistic_matches_scipy() -> None:
    rng = np.random.default_rng(1)
    matrix = rng.normal(size=(8, 4))
    results = [_result(f"d{i}", {f"m{j}": float(matrix[i, j]) for j in range(4)}) for i in range(8)]
    rank = rank_methods("NLL", results)
    assert rank is not None
    ref = stats.friedmanchisquare(*matrix.T)
    assert rank.friedman_chi2 == pytest.approx(ref.statistic, rel=1e-10)
    assert rank.friedman_p == pytest.approx(ref.pvalue, rel=1e-8)
    assert rank.critical_difference == pytest.approx(
        DEMSAR_Q05[4] * math.sqrt(4 * 5 / (6 * 8)), abs=2e-3
    )
    assert sum(rank.mean_ranks.values()) == pytest.approx(4 * 5 / 2)


def test_methods_missing_on_a_dataset_are_dropped_from_the_ranking() -> None:
    results = [_result("a", {"x": 0.0, "y": 1.0, "z": 2.0}), _result("b", {"x": 0.0, "y": 1.0})]
    rank = rank_methods("NLL", results)
    assert rank is not None
    assert rank.methods == ["x", "y"] and rank.dropped_methods == ["z"]


def test_cliques_join_methods_within_the_critical_difference() -> None:
    groups = cliques({"a": 1.0, "b": 1.5, "c": 3.0, "d": 3.2}, cd=1.0)
    assert groups == [["a", "b"], ["c", "d"]]


def _write_runs(tmp: Path, n_seeds: int = 6) -> None:
    """Two datasets (one drawn by the suite, one resampled), three methods, a failed row."""
    rng = np.random.default_rng(2)
    for seed in range(n_seeds):
        rows = []
        for dataset, split in (("design", "suite"), ("realset", seed)):
            base = rng.normal(0.0, 0.05)
            for method, offset in (("good", 0.0), ("close", 0.01), ("bad", 1.0)):
                rows.append(
                    {
                        "Suite": "joint_regression",
                        "Method": f"joint_regression/{method}",
                        "Dataset": dataset,
                        "NLL": base + offset + rng.normal(0.0, 0.05),
                        "ES": base + offset,
                        "SplitSeed": split,
                        "NTrain": 800,
                        "NTest": 200,
                        "Notes": "",
                    }
                )
            rows.append(
                {
                    "Suite": "joint_regression",
                    "Method": "joint_regression/oracle_truth",
                    "Dataset": dataset,
                    "NLL": -10.0,
                    "SplitSeed": split,
                }
            )
            rows.append(
                {
                    "Suite": "joint_regression",
                    "Method": "joint_regression/broken",
                    "Dataset": dataset,
                    "NLL": -20.0,
                    "Notes": "failed: RuntimeError: boom",
                    "SplitSeed": split,
                }
            )
        payload = {"artifact": "harness_run", "config": {"seed": seed}, "rows": rows}
        (tmp / f"joint_regression__all__seed{seed}.json").write_text(json.dumps(payload))


def test_end_to_end_on_run_files(tmp_path: Path) -> None:
    _write_runs(tmp_path)
    scores = load_scores(sorted(tmp_path.glob("*.json")), ["NLL"], suite="joint_regression")
    methods = {key[2] for key in scores["NLL"]}
    assert methods == {"good", "close", "bad"}  # oracle excluded, failed row dropped
    per_dataset, ranks = analyse(scores)
    modes = {r.dataset: r.split_mode for r in per_dataset}
    assert modes == {"design": "independent", "realset": "resampled"}
    real = next(r for r in per_dataset if r.dataset == "realset")
    assert real.test_train_ratio == pytest.approx(0.25)
    for res in per_dataset:
        flags = {m.method: m.not_worse for m in res.methods}
        assert flags["bad"] is False
        assert res.best in {"good", "close"}
    assert ranks[0].n_not_worse["bad"] == 0


def test_cli_writes_json_markdown_and_figures(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    _write_runs(runs)
    out = tmp_path / "out"
    code = main(
        [
            str(runs),
            "--suite",
            "joint_regression",
            "--metrics",
            "NLL",
            "ES",
            "--json-out",
            str(out / "stats.json"),
            "--md-out",
            str(out / "stats.md"),
            "--cd-dir",
            str(out / "figs"),
        ]
    )
    assert code == 0
    payload = json.loads((out / "stats.json").read_text())
    assert {r["metric"] for r in payload["ranks"]} == {"NLL", "ES"}
    assert "## NLL" in (out / "stats.md").read_text()
    assert (out / "figs" / "cd_NLL.png").stat().st_size > 0


def test_wilcoxon_against_the_top_method_is_holm_adjusted() -> None:
    near = [0.05, -0.04, 0.03, -0.06, 0.02, 0.07, -0.01, 0.08, -0.09, 0.1]  # 6 above top, 4 below
    results = [_result(f"d{i}", {"top": 0.0, "near": near[i], "far": 1.0 + i}) for i in range(10)]
    rank = rank_methods("NLL", results)
    assert rank is not None
    assert set(rank.wilcoxon_vs_top) == {"near", "far"}
    raw_far = stats.wilcoxon([1.0 + i for i in range(10)], zero_method="zsplit").pvalue
    assert rank.wilcoxon_vs_top["far"] >= raw_far
    assert rank.wilcoxon_vs_top["far"] < 0.05 < rank.wilcoxon_vs_top["near"]


def test_suffixed_rerun_pairs_with_the_original_rows(tmp_path: Path) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    before.mkdir()
    after.mkdir()
    _write_runs(before)
    _write_runs(after)
    scores = load_scores(
        [*sorted(before.glob("*.json")), *[(p, "@after") for p in sorted(after.glob("*.json"))]],
        ["NLL"],
    )
    methods = {key[2] for key in scores["NLL"]}
    assert {"good", "good@after"} <= methods
    code = main(
        [str(before), f"{after}::@after", "--metrics", "NLL", "--md-out", str(tmp_path / "s.md")]
    )
    assert code == 0 and "good@after" in (tmp_path / "s.md").read_text()

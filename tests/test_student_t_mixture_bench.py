"""Tests for the StudentTMixture battle-test benchmark (harness.student_t_mixture, tools/student_t_mixture_bench.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats
from torchregress.losses import StudentTMixture

from harness.student_t_mixture import heads, parity, perf, report, tasks
from harness.student_t_mixture import stats as hstats

# ---------------------------------------------------------------------------
# tasks: oracle densities are normalised and consistent with the samplers
# ---------------------------------------------------------------------------

X0 = np.array([[0.3, -0.7, 1.1, 0.4]])


def test_mvt_logpdf_matches_scipy() -> None:
    rng = np.random.default_rng(0)
    y, mu = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
    chol = np.tril(rng.normal(scale=0.3, size=(5, 3, 3)), -1) + np.eye(3)
    for df in (3.0, math.inf):
        got = tasks.mvt_logpdf(y, mu, chol, df)
        for i in range(5):
            cov = chol[i] @ chol[i].T
            ref = (
                stats.multivariate_normal(mu[i], cov).logpdf(y[i])
                if math.isinf(df)
                else stats.multivariate_t(mu[i], cov, df=df).logpdf(y[i])
            )
            assert got[i] == pytest.approx(ref, abs=1e-12)


@pytest.mark.parametrize("name", ["heavy_t", "skewed", "bimodal", "heteroscedastic"])
def test_bivariate_oracle_integrates_to_one_and_matches_sampler(name: str) -> None:
    sampler, logpdf, _ = tasks.SYNTHETIC[name]
    g = np.linspace(-30, 30, 1201)
    h = g[1] - g[0]
    grid = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    dens = np.exp(logpdf(np.repeat(X0, len(grid), 0), grid))
    assert dens.sum() * h * h == pytest.approx(1.0, abs=2e-3)
    # The sampler draws from the oracle: compare the first coordinate's CDF (KS).
    marg = dens.reshape(len(g), len(g)).sum(1) * h
    cdf = np.cumsum(marg) * h
    y, _ = sampler(np.repeat(X0, 20000, 0), np.random.default_rng(1))
    p = stats.kstest(y[:, 0], lambda v: np.interp(v, g + h / 2, cdf)).pvalue
    assert p > 1e-3


def test_rare_tail_oracle_and_sampler() -> None:
    sampler, logpdf, tail = tasks.SYNTHETIC["rare_tail"]
    assert tail == 2
    x = np.array([[1.8, 0.2, -0.5, 0.3]])  # high-prevalence region
    n = 40000
    y, subsets = sampler(np.repeat(x, n, 0), np.random.default_rng(2))
    pi = float(tasks.rare_prevalence(x)[0])
    assert subsets["rare"].mean() == pytest.approx(pi, abs=4 * math.sqrt(pi * (1 - pi) / n))
    # y3 marginal from the oracle: integrate y1, y2 out on a grid.
    g12 = np.linspace(-4, 4, 81)
    h12 = g12[1] - g12[0]
    g3 = np.linspace(-8, 3, 221)
    h3 = g3[1] - g3[0]
    grid = np.stack(np.meshgrid(g12, g12, g3, indexing="ij"), -1).reshape(-1, 3)
    dens = np.exp(logpdf(np.repeat(x, len(grid), 0), grid)).reshape(81, 81, 221)
    assert dens.sum() * h12 * h12 * h3 == pytest.approx(1.0, abs=5e-3)
    m3 = dens.sum((0, 1)) * h12 * h12
    cdf = np.cumsum(m3) * h3
    p = stats.kstest(y[:, 2], lambda v: np.interp(v, g3 + h3 / 2, cdf)).pvalue
    assert p > 1e-3


def test_rare_tail_oracle_cdf_and_quantile() -> None:
    sampler, _, _ = tasks.SYNTHETIC["rare_tail"]
    x = np.array([[1.8, 0.2, -0.5, 0.3]])
    y, _ = sampler(np.repeat(x, 40000, 0), np.random.default_rng(5))
    cdf = tasks.rare_tail_y3_cdf
    assert (
        stats.kstest(y[:, 2], lambda v: cdf(np.repeat(x, len(v), 0), np.asarray(v))).pvalue > 1e-3
    )
    med = tasks.oracle_quantile(cdf, x, 0.5)
    assert cdf(x, med)[0] == pytest.approx(0.5, abs=1e-12)
    assert np.mean(y[:, 2] < med[0]) == pytest.approx(0.5, abs=0.01)


def test_auc() -> None:
    assert hstats._auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert hstats._auc(np.array([0.5, 0.5, 0.5]), np.array([0, 1, 0])) == 0.5
    assert math.isnan(hstats._auc(np.array([0.1]), np.array([1])))


def test_task_draws_are_seeded_and_paired() -> None:
    a = tasks.load_task("heavy_t", 3, smoke=True)
    b = tasks.load_task("heavy_t", 3, smoke=True)
    c = tasks.load_task("heavy_t", 4, smoke=True)
    np.testing.assert_array_equal(a.y_test, b.y_test)
    assert not np.array_equal(a.y_test, c.y_test)
    assert a.oracle_logp is not None and np.all(np.isfinite(a.oracle_logp))
    r = tasks.load_task("rare_tail", 0, smoke=True)
    assert r.tail_coord == 2 and r.subsets["rare"].any() and r.subsets["rare"].mean() < 0.05


# ---------------------------------------------------------------------------
# parity
# ---------------------------------------------------------------------------


def test_parity_smoke_passes() -> None:
    out = parity.run_parity(smoke=True)
    assert out["summary"]["n_failed"] == 0, out["summary"]["failed"]
    ops = {r["op"] for r in out["rows"]}
    assert {
        "log_prob",
        "masked_log_prob",
        "marginal_cdf",
        "marginal_quantile",
        "condition_log_prob",
    } <= ops
    assert {"log_prob_torch_dist", "observation_log_prob", "mdn_layout", "gradcheck"} <= ops
    groups = parity.summarize_by_op(out["rows"])
    assert all(g["n_failed"] == 0 for g in groups)


def test_parity_errors_handle_nonfinite() -> None:
    assert parity._errors(np.array([1.0, -np.inf]), np.array([1.0, -np.inf]))[0] == 0.0
    assert parity._errors(np.array([1.0, 0.0]), np.array([1.0, -np.inf]))[0] == math.inf
    assert parity._errors(np.array([np.nan]), np.array([1.0]))[0] == math.inf


def test_parity_detects_a_wrong_reference() -> None:
    rng = np.random.default_rng(0)
    c = parity.case_log_prob(rng, "scale_tril", 5.0, 2, 3)
    assert c.passed
    bad = parity._finish(
        parity.ParityCase("x", "log_prob", "r", tol=1e-10),
        np.array([1.0]),
        np.array([1.0 + 1e-6]),
        0.0,
    )
    assert not bad.passed


def test_diag_torch_distribution_case_refuses_p_above_one() -> None:
    with pytest.raises(ValueError, match="P = 1"):
        parity.case_torch_distributions(np.random.default_rng(0), "scale_diag", 4.0, 2, 3)


# ---------------------------------------------------------------------------
# perf: baselines compute the same quantities
# ---------------------------------------------------------------------------


def _mix_data() -> dict[str, torch.Tensor]:
    t = perf.make_data(32, 3, 4, 6, "cpu")
    return {k: v.double() if v.is_floating_point() else v for k, v in t.items()}


def test_loop_baselines_match_student_t_mixture() -> None:
    t = _mix_data()
    mix = StudentTMixture(t["logits"], t["loc"], scale_tril=t["tril"], df=perf.DF)
    torch.testing.assert_close(
        perf.loop_log_prob(t["logits"], t["loc"], t["tril"], t["x"]), mix.log_prob(t["x"])
    )
    comp = mix.component_observation_log_prob(t["z"], t["design"], t["noise"], valid=t["valid"])
    torch.testing.assert_close(
        perf.loop_observation_nll(
            t["logits"], t["loc"], t["tril"], t["design"], t["noise"], t["z"], t["valid"]
        ),
        -mix.mixture_log_prob(comp),
    )
    y, n = t["z"][:, 0], t["noise"][:, 0]
    cond = mix.condition(1, y, n)
    logw, loc, chol = perf.loop_condition(t["logits"], t["loc"], t["tril"], 1, y, n)
    torch.testing.assert_close(logw, cond.log_weights)
    torch.testing.assert_close(loc, cond.loc)
    torch.testing.assert_close(chol @ chol.mT, cond.scale_tril @ cond.scale_tril.mT)
    q = mix.marginal_quantile(perf.QUANT_LEVELS)
    torch.testing.assert_close(
        perf.bisect_quantiles(mix, perf.QUANT_LEVELS).permute(1, 2, 0), q, atol=1e-9, rtol=0
    )


def test_perf_tiny_grid_and_cuda_skip() -> None:
    out = perf.run_perf(grid={"B": [64], "K": [2], "P": [3], "D": [2, 5]}, repeats=1)
    assert out["status"] == "ok" and len(out["rows"]) == 2
    assert {"logp_t", "logp_torchdist", "quant_bisect"} <= set(out["rows"][0])
    assert "logp_t" not in out["rows"][1] and "obs" in out["rows"][1]
    assert {(s["op"], s["baseline"]) for s in out["speedups"]} == set(perf.SPEEDUPS)
    if not torch.cuda.is_available():
        assert perf.run_perf(device="cuda")["status"] == "skipped"


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("head", ["gauss_diag_K1", "tlearn_full_K3", "nsf"])
def test_run_job_smoke(head: str) -> None:
    row = hstats.run_job(
        hstats.Job("rare_tail", head, 0, smoke=True), cfg=hstats.TrainConfig(max_epochs=1)
    )
    assert not row["Notes"].startswith("ERROR"), row.get("traceback")
    for key in (
        "NLL",
        "NLL_excess",
        "CRPS",
        "ES",
        "Cov95",
        "TailRatio",
        "PIT_KS",
        "NLL_rare",
        "Cov95_rare",
        "Bias_rare",
        "Cov95_rare_oracle",
        "Bias_rare_oracle",
        "TailMassRatio",
        "RareAUC",
        "RareAUC_oracle",
    ):
        assert isinstance(row[key], float) and math.isfinite(row[key]), key
    assert row["SyntheticFallback"] is False and row["Dataset"] == "rare_tail"
    assert (row["df"] is not None) == (head == "tlearn_full_K3")


def test_run_job_reports_errors_instead_of_raising() -> None:
    row = hstats.run_job(hstats.Job("no_such_task", "nsf", 0, smoke=True))
    assert row["Notes"].startswith("ERROR")


def test_metrics_calibrated_oracle_like_prediction() -> None:
    rng = np.random.default_rng(0)
    n = 20000
    y = rng.normal(size=(n, 2))
    data = tasks.TaskData(
        "t",
        y[:10].astype(np.float32),
        y[:10],
        y.astype(np.float32),
        y,
        oracle_logp=stats.norm.logpdf(y).sum(1),
    )
    pred = {
        "logp": stats.norm.logpdf(y).sum(1),
        "rows": np.arange(n),
        "crps": np.full((n, 2), 0.5),
        "es": np.full(n, 1.0),
        "median": np.zeros((n, 2)),
        "pit": stats.norm.cdf(y),
    }
    m = hstats.metrics(data, pred, n)
    assert m["NLL_excess"] == pytest.approx(0.0)
    assert m["Cov95"] == pytest.approx(0.95, abs=0.01) and m["Cov68"] == pytest.approx(
        0.68, abs=0.01
    )
    assert m["TailRatio"] == pytest.approx(1.0, abs=0.2)
    assert m["PIT_KS"] < 0.02
    assert m["NMAD"] == pytest.approx(1.0, abs=0.03)


def _rows(values: dict[str, list[float]], task: str = "t") -> list[dict[str, object]]:
    return [
        {"Dataset": task, "Method": h, "seed": s, "NLL": v, "Notes": ""}
        for h, vs in values.items()
        for s, v in enumerate(vs)
    ]


def test_paired_verdicts() -> None:
    rows = _rows(
        {"a": [1.0, 1.1, 0.9, 1.05], "b": [1.5, 1.6, 1.4, 1.55], "c": [1.2, 0.8, 1.0, 1.1]}
    )
    assert hstats.paired(rows, "t", "NLL", "a", "b").verdict == "a"
    assert hstats.paired(rows, "t", "NLL", "b", "a").verdict == "b"
    assert hstats.paired(rows, "t", "NLL", "a", "c").verdict == "noise"
    assert hstats.paired(rows[:1] + rows[4:5], "t", "NLL", "a", "b").verdict == "n/a"


def test_summary_flags_and_comparisons() -> None:
    rows = _rows(
        {
            "gauss_full_K3": [1.0, 1.1, 0.9],
            "t5_full_K3": [0.8, 0.9, 0.7],
            "gauss_diag_K3": [0.85, 0.75, 0.8],
            "nsf": [2.0, 2.1, 1.9],
        }
    )
    summary = hstats.summarize(rows)
    entry = next(s for s in summary if s["head"] == "t5_full_K3")
    assert entry["NLL"] == pytest.approx(0.8) and entry["NLL_std"] == pytest.approx(0.1)
    flags = hstats.noise_flags(rows, summary)["t"]
    assert (
        flags["t5_full_K3"] == "best"
        and flags["gauss_diag_K3"] == "tie"
        and flags["nsf"] == "worse"
    )
    comps = hstats.comparisons(rows, summary)
    best = next(c for c in comps if c["pair"] == "best_t vs best_gauss" and c["metric"] == "NLL")
    assert (best["a"], best["b"]) == ("t5_full_K3", "gauss_diag_K3")


# ---------------------------------------------------------------------------
# report + CLI
# ---------------------------------------------------------------------------


def test_report_and_cli_roundtrip(tmp_path: Path) -> None:
    import tools.student_t_mixture_bench as cli

    st = hstats.run_stats(
        tasks=["heavy_t"],
        heads=["gauss_full_K1", "t5_full_K1"],
        seeds=[0, 1],
        smoke=True,
        workers=1,
    )
    assert st["aggregate"]["n_error"] == 0
    st["provenance"] = {"versions": {}, "torchregress_git": {"commit": "abc"}, "harness_git": {}}
    cli.write(tmp_path / "stats.json", st)
    cli.write(tmp_path / "parity.json", parity.run_parity(smoke=True) | {"provenance": {}})
    cli.write(
        tmp_path / "perf_cuda.json",
        perf.run_perf(device="cuda")
        if not torch.cuda.is_available()
        else {"status": "skipped", "device": "cuda", "rows": []},
    )
    (tmp_path / cli.NARRATIVE).write_text("Interpretation goes here.")
    assert cli.main(["report", "--out", str(tmp_path)]) == 0
    text = (tmp_path / "REPORT.md").read_text()
    for needle in (
        "## Verdict",
        "## 1. Parity",
        "## 2. Performance",
        "skipped",
        "### heavy_t",
        "Paired comparisons",
        "Interpretation goes here.",
    ):
        assert needle in text, needle
    payload = json.loads((tmp_path / "stats.json").read_text())
    assert cli._restore(cli._clean({"a": [math.inf, 1.0]})) == {"a": [math.inf, 1.0]}
    assert payload["rows"][0]["Suite"] == "student_t_mixture"


def test_heads_cover_the_requested_families() -> None:
    fams = {h.family for h in heads.HEADS.values()}
    assert fams == {"gauss_diag", "gauss_full", "t_fixed", "t_learn", "flow"}
    assert {h.n_components for h in heads.HEADS.values() if h.kind == "mdn"} == {1, 3}
    text = report.render(parity=None, perfs=[], stats=None)
    assert text.startswith("# StudentTMixture battle test")

"""Contracts for the likelihood-inference suite (smoke mode, single process)."""

from __future__ import annotations

import importlib.util
import math
from typing import Any

import numpy as np
import pytest
import torch
from suites.tabular.likelihood_inference import (
    DESIGNS,
    LEVELS,
    Fit,
    LikelihoodInferenceSuite,
    _stack,
    summarize,
    wilks_threshold_error,
)

from harness.runners import HarnessConfig

PROVENANCE = (
    "Method",
    "Library",
    "LibraryVersion",
    "Dataset",
    "Suite",
    "SourceURL",
    "SyntheticFallback",
    "Device",
    "Notes",
)
METRICS = (
    "Bias",
    "RMSE",
    "PullMean",
    "PullWidth",
    "Coverage68",
    "Coverage90",
    "Coverage95",
    "Width68",
    "EstDiffVsReference",
    "EndpointDiffVsReference",
    "AtBoundFraction",
    "train_s",
    "eval_s",
)
LEARNED = ("tr_FlowScore", "tr_RatioClassifierScore")
HAS_IMINUIT = importlib.util.find_spec("iminuit") is not None


@pytest.fixture(scope="module")
def smoke_rows() -> dict[str, dict[str, dict[str, Any]]]:
    """One smoke run of every method on every design: ``{design: {method: row}}``."""
    suite = LikelihoodInferenceSuite()
    config = HarnessConfig(seed=0, smoke=True)
    out = {}
    for name in DESIGNS:
        rows = suite.run(name, config=config)
        assert [r["Method"] for r in rows] == [f"{suite.name}/{m}" for m in suite.methods()]
        out[name] = {r["Method"].split("/")[1]: r for r in rows}
    return out


def _status(row: dict[str, Any]) -> str:
    notes = str(row["Notes"])
    return notes.split(":", 1)[0] if notes.startswith(("failed", "skipped")) else "ok"


def test_suite_metadata() -> None:
    suite = LikelihoodInferenceSuite()
    assert suite.name == "likelihood_inference"
    assert suite.description
    assert suite.supported_datasets == [
        "lik_gaussian_mu_sigma",
        "lik_exponential_small_n",
        "lik_bivariate_mean",
        "lik_hetero_line_masked",
    ]
    assert suite.methods() == [
        "tr_MaximizeScore_Profile",
        "tr_FlowScore",
        "tr_RatioClassifierScore",
        "closed_form_reference",
        "scipy_optimize",
        "iminuit_MIGRAD_MINOS",
    ]
    libraries = [suite.library_name(m) for m in suite.methods()]
    assert libraries == ["torchregress"] * 3 + ["reference", "scipy", "iminuit"]
    assert all(suite.method_notes(m) for m in suite.methods())
    config = HarnessConfig(smoke=True)
    for call in (
        lambda: suite.fit("tr_FlowScore", {}, config),
        lambda: suite.predict("tr_FlowScore", None, np.zeros((1, 1)), config),
        lambda: suite.evaluate("tr_FlowScore", {}, np.zeros(1), config),
    ):
        with pytest.raises(NotImplementedError):
            call()


@pytest.mark.parametrize("name", list(DESIGNS))
def test_torch_score_is_minus_the_numpy_nll(name: str) -> None:
    """Every comparator must fit the same likelihood (masked NaN responses included)."""
    design = DESIGNS[name]
    rng = np.random.default_rng(3)
    data = np.stack([design.draw(rng, design.n, design.truth) for _ in range(3)])
    box = np.asarray(design.bounds)
    theta = rng.uniform(0.25, 0.75, size=(3, len(box))) * (box[:, 1] - box[:, 0]) + box[:, 0]
    score = design.score(torch.as_tensor(theta), torch.as_tensor(data)).numpy()
    expected = [-design.nll(t, d) for t, d in zip(theta, data, strict=True)]
    assert np.all(np.isfinite(score))
    np.testing.assert_allclose(score, expected, rtol=1e-12)


def test_masked_line_design_hides_a_fifth_of_the_responses() -> None:
    design = DESIGNS["lik_hetero_line_masked"]
    data = design.draw(np.random.default_rng(0), design.n, design.truth)
    masked = data[:, 3] == 0.0
    assert masked.sum() == design.n // 5 == 20
    assert np.isnan(data[masked, 1]).all() and np.isfinite(data[~masked]).all()


def test_summarize_known_values() -> None:
    fit = Fit(
        estimate=np.array([[0.4], [0.6]]),
        error=np.array([[0.1], [0.2]]),
        lower=np.array([[[0.3]] * 3, [[0.55]] * 3]),
        upper=np.array([[[0.6]] * 3, [[0.65]] * 3]),
        at_bound=np.array([[[False]] * 3, [[True]] * 3]),
        lam_truth=np.array([0.2, 3.5]),
    )
    out = summarize(fit, (0.5,), reference=fit, joint_thresholds=(1.0, 3.0))
    assert out["Bias"] == pytest.approx(0.0)
    assert out["RMSE"] == pytest.approx(0.1)
    assert out["PullMean"] == pytest.approx(-0.25)  # pulls are -1 and +0.5
    assert out["PullWidth"] == pytest.approx(np.std([-1.0, 0.5], ddof=1))
    assert out["Coverage68"] == out["Coverage90"] == out["Coverage95"] == pytest.approx(0.5)
    assert out["Width68"] == pytest.approx(0.2)
    assert out["AtBoundFraction"] == pytest.approx(0.5)
    assert out["EstDiffVsReference"] == out["EndpointDiffVsReference"] == 0.0
    assert out["JointCoverage68"] == pytest.approx(0.5)
    assert out["JointCoverage95"] == pytest.approx(0.5)
    for key in ("Bias", "RMSE", "PullMean", "PullWidth", "Coverage68", "Width68"):
        assert out[f"{key}_p0"] == pytest.approx(out[key])


@pytest.mark.parametrize("name", ["lik_bivariate_mean", "lik_hetero_line_masked"])
def test_closed_form_coverage_is_nominal_for_gaussian_linear_designs(name: str) -> None:
    """For a Gaussian-linear model the likelihood-ratio intervals cover exactly."""
    design = DESIGNS[name]
    n_rep = 500
    fits = [
        LikelihoodInferenceSuite._fit_reference(
            design, design.draw(np.random.default_rng(1000 + rep), design.n, design.truth)
        )
        for rep in range(n_rep)
    ]
    out = summarize(_stack(fits), design.truth)
    for level, tag in zip(LEVELS, ("68", "90", "95"), strict=True):
        tolerance = 4.0 * math.sqrt(level * (1.0 - level) / n_rep)
        assert abs(out[f"Coverage{tag}"] - level) < tolerance
    assert abs(out["PullMean"]) < 4.0 / math.sqrt(n_rep)
    assert out["PullWidth"] == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("name", list(DESIGNS))
def test_smoke_rows_schema(smoke_rows: dict[str, dict[str, dict[str, Any]]], name: str) -> None:
    for method, row in smoke_rows[name].items():
        assert all(key in row for key in PROVENANCE), method
        assert row["Dataset"] == name and row["Suite"] == "likelihood_inference"
        assert row["SyntheticFallback"] is False
        if _status(row) != "ok":
            continue
        for key in METRICS:
            assert np.isfinite(row[key]), (method, key)
        n_params = len(DESIGNS[name].params)
        assert all(f"Coverage95_p{j}" in row for j in range(n_params))
        assert row["Replications"] == (2 if method in LEARNED else 10)
        assert row["Parameters"].count("=") == n_params


@pytest.mark.parametrize("name", list(DESIGNS))
def test_reference_and_torchregress_rows_do_not_fail(
    smoke_rows: dict[str, dict[str, dict[str, Any]]], name: str
) -> None:
    rows = smoke_rows[name]
    for method in ("tr_MaximizeScore_Profile", "closed_form_reference", "scipy_optimize"):
        assert _status(rows[method]) == "ok", rows[method]["Notes"]
    learned_runs = DESIGNS[name].simulate is not None
    assert learned_runs == (name == "lik_gaussian_mu_sigma")
    for method in LEARNED:
        assert _status(rows[method]) == ("ok" if learned_runs else "skipped"), rows[method]["Notes"]
        if learned_runs:
            assert rows[method]["amortized_train_s"] > 0.0
    assert rows["closed_form_reference"]["EstDiffVsReference"] == 0.0
    assert rows["closed_form_reference"]["AtBoundFraction"] == 0.0


@pytest.mark.parametrize("name", list(DESIGNS))
def test_analytic_score_estimates_match_closed_form(
    smoke_rows: dict[str, dict[str, dict[str, Any]]], name: str
) -> None:
    """maximize_score / profile_interval reproduce the closed form on analytic scores."""
    row = smoke_rows[name]["tr_MaximizeScore_Profile"]
    assert row["EstDiffVsReference"] < 1e-7
    assert row["EndpointDiffVsReference"] < 1e-6
    assert row["AtBoundFraction"] == 0.0


@pytest.mark.parametrize("name", list(DESIGNS))
def test_scipy_row_confirms_the_closed_form(
    smoke_rows: dict[str, dict[str, dict[str, Any]]], name: str
) -> None:
    """Independent numerical check of the reference (no torchregress involved)."""
    row = smoke_rows[name]["scipy_optimize"]
    assert row["EstDiffVsReference"] < 5e-6  # finite-difference gradients
    assert row["EndpointDiffVsReference"] < 1e-8


def test_joint_region_metrics(smoke_rows: dict[str, dict[str, dict[str, Any]]]) -> None:
    rows = smoke_rows["lik_bivariate_mean"]
    analytic = rows["tr_MaximizeScore_Profile"]
    assert analytic["JointStatDiffVsReference"] < 1e-9
    assert analytic["WilksThresholdErr"] < 1e-12
    assert wilks_threshold_error() == analytic["WilksThresholdErr"]
    for method in ("tr_MaximizeScore_Profile", "closed_form_reference", "scipy_optimize"):
        for key in ("JointCoverage68", "JointCoverage95"):
            assert rows[method][key] == rows["closed_form_reference"][key], (method, key)
            assert 0.0 <= rows[method][key] <= 1.0
    assert "JointCoverage68" not in smoke_rows["lik_gaussian_mu_sigma"]["closed_form_reference"]


@pytest.mark.parametrize("name", list(DESIGNS))
def test_iminuit_row_is_valid_or_cleanly_missing(
    smoke_rows: dict[str, dict[str, dict[str, Any]]], name: str
) -> None:
    row = smoke_rows[name]["iminuit_MIGRAD_MINOS"]
    assert row["Library"] == "iminuit"
    if not HAS_IMINUIT:
        assert str(row["Notes"]).startswith("failed: ModuleNotFoundError"), row["Notes"]
        assert row["LibraryVersion"] == "not installed"
        return
    assert _status(row) == "ok", row["Notes"]
    # MIGRAD stops at EDM < 1e-9 and MINOS at its own crossing tolerance.
    assert row["EstDiffVsReference"] < 1e-3
    assert row["EndpointDiffVsReference"] < 5e-3


def test_smoke_run_is_reproducible(smoke_rows: dict[str, dict[str, dict[str, Any]]]) -> None:
    name = "lik_exponential_small_n"
    suite = LikelihoodInferenceSuite()
    suite.methods = lambda: ["tr_MaximizeScore_Profile"]  # type: ignore[method-assign]
    (again,) = suite.run(name, config=HarnessConfig(seed=0, smoke=True))
    first = smoke_rows[name]["tr_MaximizeScore_Profile"]
    for key in ("Bias", "RMSE", "PullWidth", "Width68", "EndpointDiffVsReference"):
        assert again[key] == first[key], key


def test_unknown_design_gives_failed_rows() -> None:
    rows = LikelihoodInferenceSuite().run("diabetes", config=HarnessConfig(smoke=True))
    assert rows and all(str(r["Notes"]).startswith("failed") for r in rows)

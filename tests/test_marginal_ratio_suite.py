"""Smoke and contract tests for the marginal_ratio suite (nuisance marginalisation)."""

from __future__ import annotations

import math

import pytest
import torch
from suites.tabular import marginal_ratio as MR
from suites.tabular.marginal_ratio import (
    DESIGNS,
    INTEREST,
    P_FULL_MAX,
    MarginalRatioSuite,
    _GridPosterior,
    budget_for,
    methods_for,
    oracle_posterior,
    simulate,
)
from torchregress.losses import in_batch_negative_index

from harness.runners import HarnessConfig

SMOKE = HarnessConfig(seed=0, epochs=3, smoke=True)
SMOKE_DESIGNS = ("mr_linear_p4", "mr_nonlinear_p16")
EXTERNAL = ("sbi_NPE", "sbi_NRE_C")
RATIO_ROWS = ("tr_MarginalRatioEstimator", "tr_JointRatio")
SCHEMA = ("Method", "Library", "Dataset", "Suite", "P", "NSim", "NTest", "NCal", "Notes")


def _tolerance(n_cal: int, n_test: int, a: float = 0.9) -> float:
    """Four standard deviations of split-conformal coverage (calibration + test noise)."""
    return 4.0 * math.sqrt(a * (1 - a) / (n_cal + 2) + a * (1 - a) / n_test)


@pytest.fixture(scope="module")
def smoke_rows() -> dict[str, dict[str, dict]]:
    suite = MarginalRatioSuite()
    return {
        name: {r["Method"].split("/", 1)[1]: r for r in suite.run(name, SMOKE)}
        for name in SMOKE_DESIGNS
    }


def test_metadata() -> None:
    suite = MarginalRatioSuite()
    assert suite.name == "marginal_ratio"
    assert suite.supported_datasets == list(DESIGNS)
    assert {d.p for d in DESIGNS.values() if d.kind == "linear"} == {4, 16, 64, 256}
    assert suite.library_name("oracle_exact") == "reference"
    assert suite.library_name("sbi_NPE") == "sbi"
    assert all(suite.method_notes(m) for m in suite.methods())


def test_linear_oracle_is_the_exact_gaussian_marginal() -> None:
    """Exact posterior of the interest pair against a direct Gaussian conditioning."""
    design = DESIGNS["mr_linear_p16"]
    theta, x = simulate(design, 50, seed=5)
    oracle = oracle_posterior(design, x)
    a_i, a_n = MR._loadings(design)
    a = torch.cat([a_i, a_n], 1)
    # Joint Gaussian of (theta, x): condition theta on x, keep the interest block.
    s_xx = a @ a.T + MR.SIGMA**2 * torch.eye(MR.D_OBS, dtype=torch.float64)
    gain = a.T @ torch.linalg.inv(s_xx)
    mean = (x @ gain.T)[:, list(INTEREST)]
    cov = (torch.eye(design.p, dtype=torch.float64) - gain @ a)[:2, :2]
    torch.testing.assert_close(oracle.mean(), mean)
    torch.testing.assert_close(oracle.covariance()[0], cov)


def test_grid_oracle_matches_the_gaussian_one_on_a_linear_design() -> None:
    """The quadrature posterior reproduces the closed form when the features are linear."""
    design = DESIGNS["mr_linear_p16"]
    _, x = simulate(design, 20, seed=6)
    exact, grid = oracle_posterior(design, x), _GridPosterior(design, x)
    torch.testing.assert_close(grid.mean(), exact.mean(), atol=2e-3, rtol=0)
    torch.testing.assert_close(
        grid.covariance(), exact.covariance().expand(20, 2, 2), atol=2e-3, rtol=0
    )
    y = exact.sample(5)
    torch.testing.assert_close(grid.log_prob(y), exact.log_prob(y), atol=1e-6, rtol=0)


def test_joint_ratio_negatives_come_from_in_batch_negative_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[torch.Tensor] = []

    def recording(n: int, k: int, **kw: object) -> torch.Tensor:
        index = in_batch_negative_index(n, k, **kw)  # type: ignore[arg-type]
        calls.append(index)
        return index

    monkeypatch.setattr(MR, "in_batch_negative_index", recording)
    design = DESIGNS["mr_linear_p4"]
    theta, x = simulate(design, 300, seed=1)
    b = MR.Budget(300, 10, 10, 64, 10, 1, 1, batch_size=64)
    fitted = MR._fit_joint_ratio(design, {"theta": theta, "x": x}, b, seed=0)
    assert calls and all(not bool((ix == torch.arange(len(ix)).unsqueeze(1)).any()) for ix in calls)
    assert all(ix.shape[1] == max(1, ix.shape[0] // 2) for ix in calls)
    pred = fitted.make(x[:5])
    assert pred.event_dim == 2 and not pred.has_density


@pytest.mark.parametrize("name", SMOKE_DESIGNS)
def test_smoke_rows(smoke_rows: dict, name: str) -> None:
    rows = smoke_rows[name]
    assert list(rows) == methods_for(name)
    for method, row in rows.items():
        for key in SCHEMA:
            assert key in row, (method, key)
        note = str(row["Notes"])
        if method in EXTERNAL:
            if note.startswith("failed"):
                assert note.startswith("failed: ModuleNotFoundError"), note
            continue
        if method == "tr_JointRegressor_full" and DESIGNS[name].p > P_FULL_MAX:
            assert note.startswith("skipped:")
            continue
        assert not note.startswith(("failed", "skipped")), (method, note)
        for key in ("MeanErr", "SdRatio", "EnergyDist", "SBC_minP", "Coverage90", "LogVolume90"):
            assert row[key] is not None and math.isfinite(row[key]), (method, key)
        if method in RATIO_ROWS:
            assert row["ESSMin"] > 0 and row["NormZMedian"] > 0
        assert (row["NLL"] is not None) == row["HasDensity"], method


@pytest.mark.parametrize("name", SMOKE_DESIGNS)
def test_oracle_has_the_best_nll(smoke_rows: dict, name: str) -> None:
    rows = smoke_rows[name]
    assert rows["oracle_exact"]["NLLGapToOracle"] == 0.0
    for method, row in rows.items():
        gap = row.get("NLLGapToOracle")
        if gap is not None and method != "oracle_exact":
            assert gap >= -3.0 * row["NLLGapSE"], (method, gap, row["NLLGapSE"])


@pytest.mark.parametrize("name", SMOKE_DESIGNS)
def test_conformal_coverage_within_binomial_noise(smoke_rows: dict, name: str) -> None:
    b = budget_for(SMOKE)
    tol = _tolerance(b.n_cal, b.n_test)
    for method, row in smoke_rows[name].items():
        if row.get("Coverage90") is not None:
            assert abs(row["Coverage90"] - 0.9) <= tol, (method, row["Coverage90"], tol)


def test_unknown_dataset() -> None:
    rows = MarginalRatioSuite().run("nope", SMOKE)
    assert rows and all(str(r["Notes"]).startswith("failed: ValueError") for r in rows)

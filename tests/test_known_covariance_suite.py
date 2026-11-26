"""Smoke and contract tests for the known-plus-learned covariance likelihood suite."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy import stats
from suites.tabular.known_covariance import (
    _METHODS_BY_DATASET,
    DESIGNS,
    MISSING_FRACTION,
    KnownCovarianceSuite,
    _truth,
    make_data,
    parity_problem,
    scipy_masked_nll,
)
from torchregress.losses import (
    KnownCovarianceGaussianNLL,
    KnownCovarianceGaussianResult,
    known_covariance_gaussian_nll,
)

from harness.runners import HarnessConfig

SMOKE = HarnessConfig(seed=0, epochs=2, smoke=True)
SCHEMA = (
    "Method",
    "Library",
    "LibraryVersion",
    "Dataset",
    "Suite",
    "SourceURL",
    "SyntheticFallback",
    "Device",
    "train_s",
    "eval_s",
    "Notes",
)
TRAINED_METRICS = (
    "NLL",
    "NLLGapToOracle",
    "RMSE",
    "MeanRMSE",
    "Chi2PerDof",
    "Chi2PerDofSE",
    "Coverage68",
    "Coverage95",
    "MeanLogDetPerDof",
)


def test_suite_metadata() -> None:
    suite = KnownCovarianceSuite()
    assert suite.name == "known_covariance"
    assert suite.supported_datasets == list(DESIGNS) == list(_METHODS_BY_DATASET)
    assert set(suite.methods()) == {m for ms in _METHODS_BY_DATASET.values() for m in ms}
    assert suite.library_name("oracle_truth") == "reference"
    assert suite.library_name("parity_scipy_logpdf") == "scipy"
    assert suite.library_name("parity_torch_mvn") == "torch"
    assert suite.library_name("tr_KnownCov_NoScatter") == "torchregress"
    assert all(suite.method_notes(m) for m in suite.methods())


@pytest.mark.parametrize("name", list(DESIGNS))
def test_generator_ground_truth_contract(name: str) -> None:
    design = DESIGNS[name]
    data = make_data(design, HarnessConfig(seed=3, smoke=True))
    assert set(data) == {"train", "val", "test"}
    for part in data.values():
        n = len(part["x"])
        mask = part["mask"]
        assert part["x"].shape == (n, 6) and part["y"].shape == (n, design.d)
        # Missing measurements are NaN (value and known covariance), never zero-noise zeros.
        assert np.isnan(part["y"][~mask]).all() and np.isfinite(part["y"][mask]).all()
        if design.dense_known:
            pair = mask[:, :, None] & mask[:, None, :]
            assert part["known"].shape == (n, design.d, design.d)
            assert np.isnan(part["known"][~pair]).all() and np.isfinite(part["known"][pair]).all()
            off = part["known_full"][:, ~np.eye(design.d, dtype=bool)]
            assert np.abs(off).max() > 0  # correlated known errors
            assert np.array_equal(part["known_full"], part["known_full"].transpose(0, 2, 1))
        else:
            assert part["known"].shape == (n, design.d)
            assert np.isnan(part["known"][~mask]).all() and (part["known"][mask] > 0).all()
        assert abs((1.0 - mask.mean()) - MISSING_FRACTION) < 0.05
        assert np.linalg.eigvalsh(part["total"]).min() > 0
        # Heteroscedastic known errors: the known variances differ from row to row.
        known_var = np.diagonal(part["total"], axis1=1, axis2=2) - part["model_var"]
        if part["model_factor"] is not None:
            known_var = known_var - (part["model_factor"] ** 2).sum(-1)
        assert known_var.std(axis=0).min() > 0
    if design.scatter == "fractional":
        assert (data["train"]["mean"] > 0).all()
    assert (design.rank > 0) == (data["train"]["model_factor"] is not None)


def test_draws_depend_on_seed_only() -> None:
    design = DESIGNS["kc_multitarget_d4"]
    a = make_data(design, HarnessConfig(seed=5, smoke=True))["test"]
    b = make_data(design, HarnessConfig(seed=5, smoke=True))["test"]
    c = make_data(design, HarnessConfig(seed=6, smoke=True))["test"]
    assert np.array_equal(a["y_full"], b["y_full"]) and np.array_equal(a["mask"], b["mask"])
    assert not np.array_equal(a["y_full"], c["y_full"])


@pytest.mark.parametrize("name", list(DESIGNS))
def test_truth_is_in_the_matched_model_class(name: str) -> None:
    """The matched loss at the true parameters and true mean is the oracle likelihood."""
    design = DESIGNS[name]
    test = make_data(design, HarnessConfig(seed=1, smoke=True))["test"]
    truth = _truth(design)
    if design.scatter == "fractional":
        loss = KnownCovarianceGaussianNLL(design.d, scatter="fractional", reduction="none")
        assert loss.log_fraction is not None
        loss.log_fraction.data = torch.from_numpy(np.log(truth["fraction"]))
    else:
        loss = KnownCovarianceGaussianNLL(
            design.d, scatter="constant", rank=design.rank, factor="constant", reduction="none"
        )
        assert loss.factor_weight is not None
        loss.factor_weight.data = torch.from_numpy(truth["factor"])
    assert loss.log_floor is not None
    loss.log_floor.data = torch.from_numpy(np.log(truth["floor"]))
    key = "known_covariance" if design.dense_known else "known_variance"
    known = {key: torch.from_numpy(test["known"])}
    mean, y, mask = (torch.from_numpy(test[k]) for k in ("mean", "y", "mask"))
    with torch.no_grad():
        by_class = loss(mean, y, mask=mask, **known)
    reference = scipy_masked_nll(test["y_full"] - test["mean"], test["total"], test["mask"])
    np.testing.assert_allclose(by_class.numpy(), reference, atol=1e-10, rtol=0)


def test_scipy_reference_marginalises_by_subsetting() -> None:
    """The reference itself: a diagonal covariance gives a sum of univariate NLLs."""
    resid = np.array([[0.3, -1.2, 0.5], [2.0, 0.1, -0.4], [1.0, 1.0, 1.0]])
    var = np.array([[0.5, 2.0, 1.5], [1.0, 0.2, 3.0], [1.0, 1.0, 1.0]])
    mask = np.array([[True, False, True], [True, True, True], [False, False, False]])
    total = var[:, :, None] * np.eye(3)
    expected = -(stats.norm.logpdf(resid, scale=np.sqrt(var)) * mask).sum(-1)
    np.testing.assert_allclose(scipy_masked_nll(resid, total, mask), expected, atol=1e-13, rtol=0)
    assert expected[2] == 0.0


@pytest.mark.parametrize("name", list(DESIGNS))
def test_parity_problem_has_edge_rows_and_matches_scipy(name: str) -> None:
    design = DESIGNS[name]
    test = make_data(design, HarnessConfig(seed=2, smoke=True))["test"]
    p = parity_problem(design, test, 64)
    mask = p["mask"]
    assert not bool(mask[0].any()) and bool(mask[1].all())
    assert bool(torch.isnan(p["resid"][~mask]).all())
    key = "known_covariance" if design.dense_known else "known_variance"
    result = known_covariance_gaussian_nll(
        p["resid"],
        model_scale=p["scale"],
        model_factor=p["factor"],
        mask=mask,
        return_whitened=True,
        **{key: p["known"]},
    )
    assert isinstance(result, KnownCovarianceGaussianResult)
    reference = scipy_masked_nll(p["resid"].numpy(), p["total"], mask.numpy())
    np.testing.assert_allclose(result.nll.numpy(), reference, atol=1e-10, rtol=0)
    assert result.nll[0] == 0 and result.dof[0] == 0 and result.dof[1] == design.d
    assert torch.equal(result.dof, mask.sum(-1).double())
    assert result.whitened is not None and bool((result.whitened[~mask] == 0).all())


@pytest.mark.parametrize("name", list(DESIGNS))
def test_smoke_rows(name: str) -> None:
    rows = KnownCovarianceSuite().run(name, SMOKE)
    assert [r["Method"] for r in rows] == [
        f"known_covariance/{m}" for m in _METHODS_BY_DATASET[name]
    ]
    by_method = {r["Method"].split("/")[1]: r for r in rows}
    for row in rows:
        assert all(key in row for key in SCHEMA), row
        assert row["Dataset"] == name and row["Suite"] == "known_covariance"
        assert row["SyntheticFallback"] is False and row["SourceURL"]
        # No torchregress, reference or parity row may fail.
        assert row["Library"] in {"torchregress", "reference", "scipy", "torch"}
        assert not row["Notes"].startswith("failed"), row["Notes"]
        assert row["train_s"] >= 0 and row["eval_s"] >= 0

    for method, row in by_method.items():
        if method.startswith("parity_"):
            continue
        for key in TRAINED_METRICS:
            assert np.isfinite(row[key]), (method, key, row[key])
        assert 0.0 <= row["Coverage68"] <= 1.0 and 0.0 <= row["Coverage95"] <= 1.0
        assert row["Chi2PerDof"] > 0 and row["Chi2PerDofSE"] > 0
        assert row["MaxJitter"] == 0.0
        assert row["NTargets"] == DESIGNS[name].d and row["NTestScored"] <= row["NTest"]
        if method.startswith("tr_"):
            assert 1 <= row["BestEpoch"] <= row["Epochs"] <= row["EpochsBudget"] == 2

    # Oracle: the true covariance is honest, so chi2 per dof is consistent with 1.
    oracle = by_method["oracle_truth"]
    n_obs = oracle["NTest"] * oracle["NTargets"] * oracle["ObservedFraction"]
    theory_se = math.sqrt(2.0 / n_obs)
    assert abs(oracle["Chi2PerDof"] - 1.0) < 4.0 * theory_se, oracle
    assert oracle["Chi2PerDofSE"] == pytest.approx(theory_se, rel=0.25)
    assert abs(oracle["Coverage68"] - 0.68) < 4.0 * math.sqrt(0.68 * 0.32 / oracle["NTestScored"])
    assert abs(oracle["Coverage95"] - 0.95) < 4.0 * math.sqrt(0.95 * 0.05 / oracle["NTestScored"])
    assert oracle["NLLGapToOracle"] == 0.0 and oracle["MeanRMSE"] == 0.0
    assert oracle["ScatterErr"] == 0.0 and oracle["DiagScatterErr"] == 0.0
    for method, row in by_method.items():
        if method.startswith("tr_"):
            assert row["NLLGapToOracle"] == pytest.approx(row["NLL"] - oracle["NLL"])

    # A row that models no intrinsic term recovers none of it; the baseline has none to report.
    assert by_method["tr_KnownCov_NoScatter"]["ScatterErr"] == pytest.approx(1.0)
    assert by_method["tr_MaskedDiagGaussian"]["ScatterErr"] is None
    matched = (
        "tr_KnownCov_Fractional"
        if name == "kc_fractional_scatter"
        else "tr_KnownCov_ConstantLowRank"
    )
    assert np.isfinite(by_method[matched]["ScatterErr"])
    if DESIGNS[name].rank > 0:
        assert np.isfinite(by_method[matched]["FactorCovErr"])
        assert by_method["tr_KnownCov_ConstantDiag"]["FactorCovErr"] == pytest.approx(1.0)
    else:
        assert np.isfinite(by_method[matched]["FractionErr"])

    # Numerical parity in float64, masked rows included.
    scipy_row = by_method["parity_scipy_logpdf"]
    assert scipy_row["NRowsEmpty"] >= 1 and scipy_row["NRowsWithMissing"] > 1
    assert scipy_row["NRowsWithMissing"] < scipy_row["NRows"]
    for key in ("MaxAbsDiff", "Chi2MaxAbsDiff", "LogDetMaxAbsDiff", "ClassMaxAbsDiff"):
        assert scipy_row[key] < 1e-9, (key, scipy_row[key])
    assert scipy_row["WhitenedMaxAbsDiff"] < 1e-9 and scipy_row["WhitenedMaxAbsMasked"] == 0.0
    assert scipy_row["DofMismatches"] == 0 and scipy_row["MaxJitter"] == 0.0
    assert scipy_row["MaxRelDiff"] < 1e-9 and scipy_row["SpeedRatio"] > 0
    torch_row = by_method["parity_torch_mvn"]
    assert torch_row["MaxAbsDiff"] < 1e-9 and torch_row["MaxRelDiff"] < 1e-9
    assert torch_row["MaxAbsDiffFull"] < 1e-9 and torch_row["MaxAbsDiffMasked"] < 1e-9
    assert torch_row["NMaskPatterns"] > 2
    assert torch_row["SpeedRatio"] > 0 and torch_row["SpeedRatioMasked"] > 0


def test_failing_method_becomes_failed_row(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr("suites.tabular.known_covariance._train", boom)
    rows = KnownCovarianceSuite().run("kc_fractional_scatter", SMOKE)
    assert sum(r["Notes"].startswith("failed") for r in rows) == 5
    for row in rows:
        method = row["Method"].split("/")[1]
        if method.startswith("tr_"):
            assert row["Notes"] == "failed: RuntimeError: boom"
            assert row["NLL"] is None and row["RMSE"] is None and row["train_s"] is None
        else:
            assert not row["Notes"].startswith("failed"), row["Notes"]


def test_unknown_design_gives_failed_rows() -> None:
    suite = KnownCovarianceSuite()
    rows = suite.run("diabetes", HarnessConfig(smoke=True))
    assert len(rows) == len(suite.methods())
    assert all(str(r["Notes"]).startswith("failed: unknown design") for r in rows)


def test_abstract_surface_is_unused() -> None:
    suite = KnownCovarianceSuite()
    with pytest.raises(NotImplementedError):
        suite.fit("oracle_truth", {}, SMOKE)
    with pytest.raises(NotImplementedError):
        suite.predict("oracle_truth", None, np.zeros((1, 6)), SMOKE)
    with pytest.raises(NotImplementedError):
        suite.evaluate("oracle_truth", {}, np.zeros(1), SMOKE)

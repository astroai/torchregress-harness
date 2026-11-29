"""Smoke and contract tests for the joint multi-target regression suite (``torchregress.joint``)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy import stats
from suites.tabular.joint_regression import (
    _SIZES_SMOKE,
    ALPHA,
    DESIGNS,
    FLOW_SAMPLED,
    LOCATION_ROWS,
    METHODS_ENV,
    MISSING_FRACTION,
    REAL_DATASETS,
    SHIFT,
    JointRegressionSuite,
    budget_for,
    make_data,
    methods_for,
    oracle_predictive,
    small_data_batch,
    true_params,
)

from harness.runners import HarnessConfig

SMOKE = HarnessConfig(seed=0, epochs=2, smoke=True)
# Smoke-run designs: a correlated Gaussian, the nuisance design and the missing-target design.
SMOKE_DESIGNS = ("joint_gauss_xcorr", "joint_nuisance_d8", "joint_missing")
SCHEMA = (
    "Method",
    "Library",
    "LibraryVersion",
    "Dataset",
    "Suite",
    "SourceURL",
    "SyntheticFallback",
    "Device",
    "NTrain",
    "NTest",
    "NTargets",
    "train_s",
    "eval_s",
    "Notes",
)
DRAW_METRICS = ("ES", "VS", "CRPS", "DependenceErr", "PreRankMinHolmP", "PreRankMin", "NDraws")
EXTERNAL = {
    "ngboost_MVN": "ngboost",
    "engression": "engression",
    "ladder_VineCopula": "pyvinecopulib",
}
# Conformal tolerance: split-conformal coverage given n calibration rows has variance about
# a(1 - a) / (n + 2) (a = 1 - ALPHA), and the empirical test coverage adds a(1 - a) / n_test.
# Four standard deviations; with the smoke split (n = n_test = 250) that is +-0.107 around 0.9,
# and about +-0.14 for joint_missing complete-row coverages (~105 complete calibration rows).
N_SD = 4.0


def _tolerance(n_cal: float, n_test: float) -> float:
    a = 1.0 - ALPHA
    return N_SD * math.sqrt(a * (1 - a) / (n_cal + 2) + a * (1 - a) / n_test)


# Rows that sample a conditional flow for their Monte Carlo moments and scores dominate the
# runtime (minutes at d = 8 even in smoke mode), so they run on joint_gauss_xcorr only; the
# other smoke designs run every other row.


def expected_methods(name: str) -> list[str]:
    methods = methods_for(name)
    if name != "joint_gauss_xcorr":
        methods = [m for m in methods if m not in FLOW_SAMPLED]
    return methods


@pytest.fixture(scope="module")
def smoke_rows() -> dict[str, list[dict]]:
    suite = JointRegressionSuite()
    out = {}
    for name in SMOKE_DESIGNS:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                "suites.tabular.joint_regression.methods_for",
                lambda dataset, name=name: expected_methods(name),
            )
            out[name] = suite.run(name, SMOKE)
    return out


def _short(row: dict) -> str:
    return row["Method"].split("/", 1)[1]


def test_suite_metadata() -> None:
    suite = JointRegressionSuite()
    assert suite.name == "joint_regression"
    assert suite.supported_datasets == [*DESIGNS, *REAL_DATASETS]
    assert suite.methods() == methods_for("joint_gauss_xcorr")
    assert "oracle_truth" not in methods_for("mt_jura")
    assert suite.library_name("oracle_truth") == "reference"
    assert suite.library_name("baseline_UnconditionalGaussian") == "reference"
    assert suite.library_name("torch_MVN_MLP") == "torch"
    assert suite.library_name("ngboost_MVN") == "ngboost"
    assert suite.library_name("engression") == "engression"
    assert suite.library_name("ladder_FlowDependence") == "torchregress"
    assert all(suite.method_notes(m) for m in suite.methods())


@pytest.mark.parametrize("name", list(DESIGNS))
def test_data_contract(name: str) -> None:
    design = DESIGNS[name]
    data = make_data(design, SMOKE)
    sizes = dict(zip(("train", "recal", "cal", "test"), _SIZES_SMOKE, strict=True))
    for part, n in sizes.items():
        p = data[part]
        assert p["x"].shape == (n, 6) and p["y_full"].shape == (n, design.d)
        assert np.isfinite(p["y_full"]).all()
        assert np.isnan(p["y"][~p["mask"]]).all()
        assert np.array_equal(p["y"][p["mask"]], p["y_full"][p["mask"]])
    observed = np.mean(np.concatenate([data[p]["mask"] for p in sizes]))
    if design.missing:
        assert abs((1.0 - observed) - MISSING_FRACTION) < 0.03
    else:
        assert observed == 1.0
    shifted = data["test_shift"]
    assert shifted["mask"].all()
    assert abs(shifted["x"][:, 0].mean() - SHIFT) < 0.15
    if design.units != (1.0, 0.0):
        # Unstandardised: targets live around 5000 with a spread of hundreds of units.
        y = data["train"]["y_full"]
        assert abs(np.median(y) - design.units[1]) < design.units[0]
        assert (y.std(0) > 0.1 * design.units[0]).all()


@pytest.mark.parametrize("name", ["joint_gauss_xcorr", "joint_nuisance_d8"])
def test_gaussian_oracle_matches_scipy(name: str) -> None:
    design = DESIGNS[name]
    data = make_data(design, SMOKE)
    x, y = data["test"]["x"][:50], data["test"]["y_full"][:50]
    lp = oracle_predictive(design, x).log_prob(torch.as_tensor(y)).numpy()
    p = true_params(design, x)
    cov = p["tril"] @ np.transpose(p["tril"], (0, 2, 1))
    ref = [stats.multivariate_normal.logpdf(y[i], p["mean"][i], cov[i]) for i in range(len(x))]
    np.testing.assert_allclose(lp, ref, rtol=1e-4, atol=1e-4)


def test_student_t_oracle_matches_scipy() -> None:
    design = DESIGNS["joint_heavy_tail"]
    data = make_data(design, SMOKE)
    x, y = data["test"]["x"][:50], data["test"]["y_full"][:50]
    lp = oracle_predictive(design, x).log_prob(torch.as_tensor(y)).numpy()
    p = true_params(design, x)
    shape = p["tril"] @ np.transpose(p["tril"], (0, 2, 1))
    ref = [stats.multivariate_t.logpdf(y[i], p["mean"][i], shape[i], df=3) for i in range(len(x))]
    np.testing.assert_allclose(lp, ref, rtol=1e-4, atol=1e-4)


def test_nongauss_oracle_is_normalised_and_matches_the_generator() -> None:
    """Importance-sampling check of the banana / sinh-arcsinh density (units included)."""
    design = DESIGNS["joint_nongauss"]
    x = make_data(design, SMOKE)["test"]["x"][:4]
    oracle = oracle_predictive(design, x)
    torch.manual_seed(0)
    draws = oracle.sample(4000)  # [4, S, 3], in the design's units
    centre, spread = draws.mean(1).unsqueeze(1), 2.0 * draws.std(1).unsqueeze(1)
    proposal = torch.distributions.Normal(centre.double(), spread.double())
    points = proposal.sample((50_000,)).squeeze(2).transpose(0, 1)  # [4, M, 3]
    log_q = proposal.log_prob(points).sum(-1)
    log_w = oracle.log_prob(points.float()).double() - log_q
    mass = torch.logsumexp(log_w, dim=1).exp() / points.shape[1]
    np.testing.assert_allclose(mass.numpy(), 1.0, atol=0.03)
    # The oracle's draws and the data generator agree in mean and spread (units: 1000 y).
    from suites.tabular.joint_regression import _draw_targets

    gen = _draw_targets(design, np.repeat(x[:1], 4000, 0), np.random.default_rng(1))
    np.testing.assert_allclose(gen.mean(0), draws[0].mean(0).numpy(), atol=0.1 * 1000)
    np.testing.assert_allclose(gen.std(0), draws[0].std(0).numpy(), rtol=0.1)


@pytest.mark.parametrize("name", SMOKE_DESIGNS)
def test_smoke_rows_schema_and_status(smoke_rows: dict[str, list[dict]], name: str) -> None:
    rows = smoke_rows[name]
    assert [_short(r) for r in rows] == expected_methods(name)
    for row in rows:
        method = _short(row)
        for key in SCHEMA:
            assert key in row, (method, key)
        assert row["Dataset"] == name and row["Suite"] == "joint_regression"
        note = str(row["Notes"])
        if method in EXTERNAL:
            # Import-gated comparators: either a clean missing-package row or a scored row.
            if note.startswith("failed"):
                assert note.startswith("failed: ModuleNotFoundError"), note
            continue
        assert not note.startswith("failed"), (method, note)
        if method == "check_WeightedGroupConformal":
            continue
        if method == "region_SLS":
            # A region method: no predictive draws or density, only the region columns.
            assert row["RegionType"] == "SLSRegion" and row["DefaultScore"] == "SLS"
            for key in ("Coverage90_SLS", "LogVolume90_SLS", "WorstSlabCoverage90"):
                assert row.get(key) is not None and math.isfinite(row[key]), (key, row.get(key))
            assert row["LogVolume90SE_SLS"] == 0.0  # K = 1: exact volume
            assert row["CondCoverageGap"] is not None
            continue
        for key in DRAW_METRICS:
            assert row.get(key) is not None, (method, key)
        assert row["DefaultScore"] in {"Latent", "HPD", "SampleBall", "Mahalanobis"}
        if row["HasDensity"]:
            assert math.isfinite(row["NLL"]) and row["NLLGapToOracle"] is not None
            assert row["HPD_KS_p"] is not None
        if row["HasLatent"]:
            assert row["LatentCalErr"] is not None
        # Gaussian heads must get a NEES verdict (a diagnostic failure is recorded in the row).
        assert not str(row.get("NEESVerdict", "")).startswith("failed"), (
            method,
            row["NEESVerdict"],
        )
        assert row["WorstSlabCoverage90"] is not None and row["CondCoverageGap"] is not None


@pytest.mark.parametrize("name", SMOKE_DESIGNS)
def test_oracle_has_the_best_nll(smoke_rows: dict[str, list[dict]], name: str) -> None:
    """No row beats the true density by more than 3 paired standard errors."""
    rows = {_short(r): r for r in smoke_rows[name]}
    assert rows["oracle_truth"]["NLLGapToOracle"] == 0.0
    for method, row in rows.items():
        gap, se = row.get("NLLGapToOracle"), row.get("NLLGapSE")
        if gap is None or method == "oracle_truth":
            continue
        assert gap >= -3.0 * se, (method, gap, se)


@pytest.mark.parametrize("name", SMOKE_DESIGNS)
def test_conformal_coverage_within_binomial_noise(
    smoke_rows: dict[str, list[dict]], name: str
) -> None:
    """Every score of every row covers 90% up to noise (any model, good or bad).

    Each coverage is checked against the tolerance of its own calibration size:
    complete-row coverages (``Coverage90_*``) were calibrated on the complete
    calibration rows, masked coverages (``Coverage90Masked_*``, joint_missing)
    on every calibration row with something observed.
    """
    rows = smoke_rows[name]
    data = make_data(DESIGNS[name], SMOKE)
    n_test = len(data["test"]["x"])
    cal_mask = data["cal"]["mask"]
    tol = _tolerance(int(cal_mask.all(1).sum()), n_test)
    tol_masked = _tolerance(int(cal_mask.any(1).sum()), n_test)
    # The estimator calibrates on its own 15% conformal split of the training rows; with
    # missing targets its complete-row region uses only the complete ones, whose count is
    # not exposed: take the 1% binomial lower bound of that count.
    n_own = max(8, round(0.15 * len(data["train"]["x"])))
    p_complete = (1.0 - DESIGNS[name].missing) ** DESIGNS[name].d
    n_own_complete = int(stats.binom.ppf(0.01, n_own, p_complete))
    checked = 0
    for row in rows:
        method = _short(row)
        if method == "check_WeightedGroupConformal":
            continue
        for key, value in row.items():
            if not isinstance(value, float) or "interest" in key:
                continue
            if key.startswith("Coverage90_"):
                assert abs(value - (1 - ALPHA)) <= tol, (method, key, value, tol)
                checked += 1
            elif key.startswith("Coverage90Masked_"):
                assert abs(value - (1 - ALPHA)) <= tol_masked, (method, key, value, tol_masked)
                checked += 1
        if "RegionCoverage90" in row:
            tol_own = _tolerance(n_own_complete, n_test)
            assert abs(row["RegionCoverage90"] - (1 - ALPHA)) <= tol_own, (method, tol_own)
        if "RegionCoverage90Masked" in row:
            tol_own_masked = _tolerance(n_own, n_test)
            assert abs(row["RegionCoverage90Masked"] - (1 - ALPHA)) <= tol_own_masked, method
    assert checked >= 60
    if DESIGNS[name].missing:
        assert any(k.startswith("Coverage90Masked_") for r in rows for k in r)
        assert any("RegionCoverage90Masked" in r for r in rows)


def test_interest_regions_and_projection(smoke_rows: dict[str, list[dict]]) -> None:
    """Nuisance design: the marginal region covers and is smaller than the joint projection."""
    rows = {_short(r): r for r in smoke_rows["joint_nuisance_d8"]}
    n = _SIZES_SMOKE[2]
    tol = _tolerance(n, _SIZES_SMOKE[3])
    for method, row in rows.items():
        if "Coverage90_interest" not in row:
            continue
        assert abs(row["Coverage90_interest"] - (1 - ALPHA)) <= tol, method
        assert abs(row["Coverage90_interest_Mahalanobis"] - (1 - ALPHA)) <= tol, method
        # The joint Mahalanobis score dominates the marginal one row by row, so the projection
        # of the 8-d ellipsoid contains the calibrated 2-d one: more coverage, more volume.
        # Exact for closed-form moments; 0.01 / 0.05 slack for heads whose moments are drawn.
        assert row["ProjCoverage90_interest"] >= row["Coverage90_interest_Mahalanobis"] - 0.01
        assert row["ProjLogVolume90_interest"] > row["LogVolume90_interest_Mahalanobis"] - 0.05
    oracle = rows["oracle_truth"]
    assert abs(oracle["NLLGapToOracle_interest"]) < 1e-4
    assert abs(oracle["NLLGapToOracleCond_interest"]) < 1e-4
    # The mixture head marginalises exactly (MaskedMarginalJoint): its marginal keeps a density
    # and equals the masked joint density row by row.
    mixture = rows["tr_JointRegressor_mixture"]
    assert mixture["InterestMarginalMasked"] and mixture["InterestMarginalHasDensity"]
    assert mixture["NLL_interest"] == pytest.approx(mixture["NLL_interest_masked"], abs=1e-4)
    # A draws-only head (Schaake shuffle) marginalises by projection: no density.
    schaake = rows["ladder_SchaakeShuffle"]
    assert not schaake["InterestMarginalHasDensity"] and not schaake["InterestMarginalMasked"]


def test_weighted_and_group_check(smoke_rows: dict[str, list[dict]]) -> None:
    row = {_short(r): r for r in smoke_rows["joint_gauss_xcorr"]}["check_WeightedGroupConformal"]
    cal_x = make_data(DESIGNS["joint_gauss_xcorr"], SMOKE)["cal"]["x"]
    n_test = row["NTestShift"]
    a = 1.0 - ALPHA
    assert abs(row["Coverage90_test_unweighted"] - a) <= _tolerance(_SIZES_SMOKE[2], n_test)
    assert abs(row["Coverage90_shift_weighted"] - a) <= _tolerance(row["CalWeightESS"], n_test)
    for g in (0, 1):
        n_g = row[f"NTest_group{g}"]
        n_cal_g = int(((cal_x[:, 0] > 0) == bool(g)).sum())
        assert abs(row[f"Coverage90_group{g}_mondrian"] - a) <= _tolerance(n_cal_g, n_g)


def test_missing_design_reports_coverage_by_mask(smoke_rows: dict[str, list[dict]]) -> None:
    rows = [r for r in smoke_rows["joint_missing"] if "CoverageByMaskTable" in r]
    assert rows
    for row in rows:
        assert row["DefaultScore"] == "Mahalanobis"
        assert row["NMaskPatterns"] >= 4


@pytest.mark.parametrize("name", ["joint_gauss_xcorr", "joint_missing"])
def test_copula_spline_row_is_an_exact_density(
    smoke_rows: dict[str, list[dict]], name: str
) -> None:
    """as_joint(GaussianCopulaSplineHead) keeps density, latent map and exact masks."""
    row = {_short(r): r for r in smoke_rows[name]}["adapter_CopulaSpline"]
    assert row["HasDensity"] and row["HasLatent"] and row["ExactMarginals"]
    assert math.isfinite(row["NLL"]) and row["LatentCalErr"] is not None
    if name == "joint_missing":
        # Exact masked density: the mask-aware Density score is calibrated with the mask.
        assert "Coverage90Masked_Density" in row


@pytest.mark.parametrize(
    ("n_train", "batch"),
    [(100, 16), (217, 16), (462, 32), (1000, 64), (2047, 128), (2048, 256), (1_000_000, 256)],
)
def test_small_training_sets_get_at_least_eight_steps_per_epoch(n_train: int, batch: int) -> None:
    assert small_data_batch(n_train) == batch
    full = HarnessConfig(seed=0, epochs=300, smoke=False)
    assert budget_for(full, n_train).batch_size == batch
    assert budget_for(full).batch_size == 256  # no row count: the budget of large sets
    if batch > 16:
        assert n_train // batch >= 8
    # the smoke budget is tiny on purpose and does not depend on the row count
    assert budget_for(SMOKE, n_train).batch_size == budget_for(SMOKE).batch_size


def test_location_rows_fit_a_point_model_and_pair_with_the_plain_rows(
    smoke_rows: dict[str, list[dict]],
) -> None:
    rows = {_short(r): r for r in smoke_rows["joint_gauss_xcorr"]}
    assert set(LOCATION_ROWS) <= set(rows)
    for name in LOCATION_ROWS:
        row, plain = rows[name], rows[name.replace("loc_", "")]
        assert row["Location"] == "mse" and plain["Location"] is None
        assert "location='mse'" in str(row["Notes"])
        assert row["BatchSize"] == plain["BatchSize"] == budget_for(SMOKE).batch_size
        # same split and budget: the two rows score the same test rows
        assert row["NTest"] == plain["NTest"] and row["NTrain"] == plain["NTrain"]
        assert math.isfinite(row["NLL"]) and math.isfinite(row["ES"])
    # the Gaussian head stays Gaussian with a point model: closed-form diagnostics run
    gaussian = rows["tr_JointRegressor_loc_gaussian"]
    assert not str(gaussian.get("NEESVerdict", "failed")).startswith("failed")


def test_method_groups_split_the_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    full = methods_for("joint_gauss_xcorr")
    monkeypatch.setenv(METHODS_ENV, "flow")
    flow = methods_for("joint_gauss_xcorr")
    monkeypatch.setenv(METHODS_ENV, "fast")
    fast = methods_for("joint_gauss_xcorr")
    monkeypatch.setenv(METHODS_ENV, "oracle_truth,region_SLS")
    assert methods_for("joint_gauss_xcorr") == ["oracle_truth", "region_SLS"]
    assert set(flow) == set(FLOW_SAMPLED) and not set(flow) & set(fast)
    assert sorted(flow + fast) == sorted(full)


def test_unknown_dataset_rows_fail_cleanly() -> None:
    rows = JointRegressionSuite().run("no_such_dataset", SMOKE)
    assert rows and all(str(r["Notes"]).startswith("failed: ValueError") for r in rows)


def test_failed_method_does_not_drop_the_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(ctx: object, method: str) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "suites.tabular.joint_regression.methods_for",
        lambda name: ["tr_JointRegressor_gaussian", "baseline_UnconditionalGaussian"],
    )
    monkeypatch.setattr("suites.tabular.joint_regression._fit_regressor", boom)
    rows = JointRegressionSuite().run("joint_gauss_xcorr", SMOKE)
    assert rows[0]["Notes"] == "failed: RuntimeError: boom" and rows[0]["NLL"] is None
    assert not str(rows[1]["Notes"]).startswith("failed") and rows[1]["NLL"] is not None

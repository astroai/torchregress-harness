"""Smoke and contract tests for the joint multi-target image suite (``image_joint``).

The suite runs on tiny synthetic images (``image_joint_toy``); the real-image
loaders are checked on miniature staged copies written to a temporary
directory, and must raise (never substitute a synthetic proxy) when the staged
data is absent.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from suites.image.image_joint import (
    _ALL,
    _BASELINE,
    _CNN,
    _EMBED_Q,
    _EMBED_TR,
    _INTEREST_ROW,
    _TOY_MISSING,
    _TOY_SIZES_SMOKE,
    ALPHA,
    METHODS_ENV,
    REAL_DATASETS,
    TOY,
    ImageJointSuite,
    load_data,
    methods_for,
)
from tools.release_jobs import EXCLUDED_DATASETS, jobs

from harness.datasets import (
    CAMELS_MAPS,
    CAMELS_PARAMS,
    GML_TARGETS,
    GZ_TARGETS,
    load_dataset,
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
    "SyntheticData",
    "Device",
    "Route",
    "NTrain",
    "NTest",
    "NTargets",
    "train_s",
    "eval_s",
    "Notes",
)
N_SD = 4.0


def _tolerance(n_cal: float, n_test: float) -> float:
    a = 1.0 - ALPHA
    return N_SD * math.sqrt(a * (1 - a) / (n_cal + 2) + a * (1 - a) / n_test)


@pytest.fixture(scope="module")
def toy_rows() -> list[dict]:
    return ImageJointSuite().run(TOY, SMOKE)


def _short(row: dict) -> str:
    return row["Method"].split("/", 1)[1]


def test_suite_metadata() -> None:
    suite = ImageJointSuite()
    assert suite.name == "image_joint"
    assert suite.supported_datasets == [*REAL_DATASETS, TOY]
    assert suite.methods() == _ALL
    assert suite.library_name(_BASELINE) == "reference"
    assert all(suite.library_name(m) == "torchregress" for m in _ALL if m != _BASELINE)
    assert all(suite.method_notes(m) for m in _ALL)
    assert _INTEREST_ROW not in methods_for("gz_decals5")
    assert _INTEREST_ROW in methods_for("camels_mtot")


def test_release_schedules_the_real_sets_only() -> None:
    pairs = set(jobs("image"))
    assert {("image_joint", d) for d in REAL_DATASETS} <= pairs
    assert ("image_joint", TOY) not in pairs
    assert TOY in EXCLUDED_DATASETS


def test_toy_data_contract() -> None:
    data = load_data(TOY, SMOKE)
    sizes = dict(zip(("train", "recal", "cal", "test"), _TOY_SIZES_SMOKE, strict=True))
    for part, n in sizes.items():
        assert data.images[part].shape == (n, 1, 24, 24)
        assert data.y[part].shape == (n, 4)
        mask = data.mask(part)
        assert mask[:, :2].all()
    observed = np.mean(np.concatenate([data.mask(p)[:, 2:] for p in sizes]))
    assert abs((1.0 - observed) - _TOY_MISSING) < 0.05
    y = data.y["train"]
    assert np.allclose(np.nanmean(y, axis=0), 0.0, atol=1e-5)
    assert np.allclose(np.nanstd(y, axis=0), 1.0, atol=1e-3)
    assert data.interest == [0, 1] and data.missing and data.synthetic


def test_toy_rows_schema_and_status(toy_rows: list[dict]) -> None:
    assert [_short(r) for r in toy_rows] == methods_for(TOY)
    for row in toy_rows:
        for key in SCHEMA:
            assert key in row, (row["Method"], key)
        assert not str(row["Notes"]).startswith("failed"), (row["Method"], row["Notes"])
        assert row["SyntheticFallback"] is False and row["SyntheticData"] is True
        assert row["train_s"] >= 0 and row["eval_s"] >= 0
    routes = {_short(r): r["Route"] for r in toy_rows}
    assert {routes[m] for m in _EMBED_TR + _EMBED_Q} == {"A"}
    assert {routes[m] for m in _CNN} == {"B"}


def test_complete_and_masked_metrics(toy_rows: list[dict]) -> None:
    for row in toy_rows:
        name = _short(row)
        if name == _INTEREST_ROW:
            assert "NLL" not in row and "ES" not in row
            continue
        assert row["NTestComplete"] >= 20
        for key in ("ES", "VS", "CRPS", "DependenceErr", "WorstSlabCoverage90", "CondCoverageGap"):
            assert np.isfinite(row[key]), (name, key)
        assert np.isfinite(row["CRPSObs"]), name
        if row["HasDensity"]:
            assert np.isfinite(row["NLL"]), name
        if row["HasDensity"] and row["ExactMarginals"]:
            assert np.isfinite(row["NLLMasked"]) and np.isfinite(row["NLLMaskedPerTarget"])
        assert "Coverage90Masked_Mahalanobis" in row, name
        assert row["NTestGroups"] >= 2 and 0 < row["Coverage90ClusterSE_Mahalanobis"] < 0.2, name
        assert 0.0 <= row["TiedAtThresholdMasked_Mahalanobis"] <= 1.0, name
        assert np.isfinite(row["ThresholdMasked_Mahalanobis"]), name
        assert row["NMaskPatterns"] >= 2
        assert row["AlwaysObserved"] == ["log_amplitude", "log_size"]


def test_conformal_coverage_within_binomial_noise(toy_rows: list[dict]) -> None:
    n_test = _TOY_SIZES_SMOKE[3]
    for row in toy_rows:
        if _short(row) == _INTEREST_ROW:
            continue
        tol_c = _tolerance(row["NCalComplete"], row["NTestComplete"])
        tol_m = _tolerance(_TOY_SIZES_SMOKE[2], n_test)
        for key, value in row.items():
            if key.startswith("Coverage90_") and "interest" not in key:
                assert abs(value - (1 - ALPHA)) <= tol_c, (row["Method"], key, value)
            if key.startswith("Coverage90Masked_"):
                assert abs(value - (1 - ALPHA)) <= tol_m, (row["Method"], key, value)


def test_interest_columns(toy_rows: list[dict]) -> None:
    by = {_short(r): r for r in toy_rows}
    tol = _tolerance(_TOY_SIZES_SMOKE[2], _TOY_SIZES_SMOKE[3])
    for name, row in by.items():
        assert row["InterestTargets"] == ["log_amplitude", "log_size"]
        assert abs(row["Coverage90_interest"] - (1 - ALPHA)) <= tol, name
        assert np.isfinite(row["LogVolume90_interest"]), name
        assert 0 < row["Coverage90ClusterSE_interest"] < 0.2, name
        if name != _INTEREST_ROW:
            assert 0.0 <= row["ProjCoverage90_interest"] <= 1.0
    assert np.isfinite(by["cnn_Gaussian"]["NLLCond_interest"])
    assert np.isfinite(by[_INTEREST_ROW]["NLL_interest"])
    for name in (*_EMBED_TR, _INTEREST_ROW):
        assert 0.0 <= by[name]["RegionCoverage90_interest"] <= 1.0, name
    for name in _EMBED_TR:
        assert 0.0 <= by[name]["RegionCoverage90Masked"] <= 1.0, name


def test_routes_go_through_the_joint_api(toy_rows: list[dict]) -> None:
    by = {_short(r): r for r in toy_rows}
    assert by["cnn_Gaussian"]["NEES"] is not None and by["cnn_Gaussian"]["HasLatent"]
    assert by["cnn_CopulaSpline"]["ExactMarginals"]
    assert by["cnn_Flow"]["HasDensity"] and not by["cnn_Flow"]["ExactMarginals"]
    assert by["cnn_Flow"]["NTrainRows"] < _TOY_SIZES_SMOKE[0]  # complete rows only
    for name in ("cnn_Quantile", "embed_QuantileGaussianCopula"):
        assert by[name]["NRecalComplete"] >= 20
    assert by["embed_JointRegressor_energy"]["HasDensity"] is False
    assert by["embed_JointRegressor_auto"]["Backbone"].startswith("resnet18")
    assert {by[m]["ValSplit"] for m in ("cnn_Gaussian", "cnn_Flow", "cnn_CopulaSpline")} == {
        "simulation"
    }
    assert by[_BASELINE]["EMIterations"] >= 2


def test_method_groups_split_the_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(METHODS_ENV, "cnn")
    assert methods_for(TOY) == [*_CNN, _BASELINE]
    monkeypatch.setenv(METHODS_ENV, "embed")
    assert methods_for("gz_decals5") == [*_EMBED_TR, *_EMBED_Q, _BASELINE]
    monkeypatch.setenv(METHODS_ENV, "cnn_Flow,baseline_UnconditionalGaussian")
    assert methods_for(TOY) == ["cnn_Flow", _BASELINE]


def test_unknown_dataset_rows_fail_cleanly() -> None:
    rows = ImageJointSuite().run("not_a_dataset", SMOKE)
    assert rows and all(r["Notes"].startswith("failed: ValueError") for r in rows)


def test_cluster_se_matches_the_binomial_error_for_singleton_clusters() -> None:
    import torch
    from suites.image.image_joint import _cluster_se

    covered = torch.tensor([True] * 90 + [False] * 10)
    se = _cluster_se(covered, np.arange(100))
    assert se == pytest.approx(math.sqrt(0.9 * 0.1 / 99), rel=1e-9)
    # Whole clusters covered or not: the error is that of 10 clusters, not 100 rows.
    blocks = torch.tensor([True] * 90 + [False] * 10)
    assert _cluster_se(blocks, np.arange(100) // 10) > 2.5 * se
    assert _cluster_se(covered, None) is None


def test_em_gaussian_recovers_the_moments_under_missingness() -> None:
    from suites.image.image_joint import em_gaussian

    rng = np.random.default_rng(3)
    cov = np.array([[1.0, 0.8, 0.3], [0.8, 1.0, 0.5], [0.3, 0.5, 1.0]])
    y = rng.multivariate_normal([1.0, -1.0, 0.0], cov, size=20000)
    mean_c, cov_c, it_c = em_gaussian(y)
    assert it_c <= 2
    assert np.allclose(mean_c, y.mean(axis=0)) and np.allclose(cov_c, np.cov(y.T, bias=True))
    # Missing at random: the third target is hidden when the first is large.
    y_mis = y.copy()
    y_mis[y[:, 0] > 1.5, 2] = np.nan
    y_mis[rng.random(len(y)) < 0.2, 1] = np.nan
    mean, est, _ = em_gaussian(y_mis)
    assert np.allclose(mean, [1.0, -1.0, 0.0], atol=0.04)
    assert np.allclose(est, cov, atol=0.05)
    # Dropping incomplete rows is biased here (the hidden entries depend on target 0).
    assert abs(np.nanmean(y_mis[:, 2]) - 0.0) > 0.05


def test_failed_method_does_not_drop_the_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    import suites.image.image_joint as mod

    real = mod._fit

    def broken(ctx, method):
        if method == "cnn_Flow":
            raise RuntimeError("boom")
        return real(ctx, method)

    monkeypatch.setenv(METHODS_ENV, "cnn_Flow,baseline_UnconditionalGaussian")
    monkeypatch.setattr(mod, "_fit", broken)
    rows = ImageJointSuite().run(TOY, SMOKE)
    notes = {_short(r): r["Notes"] for r in rows}
    assert notes["cnn_Flow"] == "failed: RuntimeError: boom"
    assert not notes[_BASELINE].startswith("failed")


# ------------------------------------------------------------------ loaders
@pytest.fixture
def staged(tmp_path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "staged"
    monkeypatch.setenv("TORCHREGRESS_HARNESS_STAGED_ROOT", str(root))
    monkeypatch.setenv("TORCHREGRESS_HARNESS_CACHE", str(tmp_path / "cache"))
    for env in ("CAMELS_CMD_ROOT", "GZ_DECALS_ROOT", "GALAXIESML_ROOT"):
        monkeypatch.delenv(env, raising=False)
    return root


@pytest.mark.parametrize("name", REAL_DATASETS)
def test_real_loaders_raise_without_staged_data(staged, name: str) -> None:
    with pytest.raises(FileNotFoundError, match="no synthetic fallback"):
        load_dataset(name)


def test_real_dataset_rows_fail_without_staged_data(staged) -> None:
    rows = ImageJointSuite().run("gz_decals5", SMOKE)
    assert rows and all(r["Notes"].startswith("failed: FileNotFoundError") for r in rows)
    assert all(r.get("SyntheticFallback") is not True for r in rows)


def test_camels_loader_splits_by_simulation(staged) -> None:
    d = staged / "camels_cmd"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    n_sims, pix = 10, 8
    np.save(d / CAMELS_MAPS, rng.uniform(1.0, 100.0, size=(n_sims * 15, pix, pix)).astype("f4"))
    params = np.column_stack(
        [rng.uniform(0.1, 0.5, n_sims), rng.uniform(0.6, 1.0, n_sims)]
        + [rng.uniform(0.25, 4.0, n_sims) for _ in range(4)]
    )
    np.savetxt(d / CAMELS_PARAMS, params)
    s = load_dataset("camels_mtot", seed=1, test_sims=2, img_size=4)
    assert s["X_train"].shape == (8 * 15, 1, 4, 4) and s["X_test"].shape == (2 * 15, 1, 4, 4)
    assert s["y_train"].shape == (120, 6)
    assert not set(s["groups_train"]) & set(s["groups_test"])
    sim = int(s["groups_test"][0])
    row = s["y_test"][0]
    assert np.allclose(row[:2], params[sim, :2], rtol=1e-5)
    assert np.allclose(row[2:], np.log10(params[sim, 2:]), rtol=1e-5)
    assert abs(float(s["X_train"].mean())) < 1e-4
    assert s["_interest"] == [0, 1] and not s.get("_synthetic_fallback")


def test_gz_loader_masks_unasked_questions(staged) -> None:
    pd = pytest.importorskip("pandas")
    d = staged / "gz_decals"
    d.mkdir(parents=True)
    n = 40
    rng = np.random.default_rng(0)
    cat: dict[str, object] = {
        "iauname": [f"J{i:03d}" for i in range(n)],
        "wrong_size_warning": [i == 0 for i in range(n)],
    }
    questions = {t.rsplit("_", 1)[0] for t in GZ_TARGETS} | {"smooth-or-featured"}
    for q in questions:
        cat[f"{q}_total-votes"] = rng.integers(0, 40, size=n)
    cat["smooth-or-featured_total-votes"] = np.where(np.arange(n) < 5, 3, 30)
    for t in GZ_TARGETS:
        cat[f"{t}_fraction"] = rng.uniform(0, 1, size=n)
    pd.DataFrame(cat).to_csv(d / "catalog_128.csv", index=False)
    np.save(d / "images_128.npy", rng.integers(0, 255, size=(n, 3, 8, 8), dtype=np.uint8))
    s = load_dataset("gz_decals5", seed=0, test_size=0.25)
    y = np.concatenate([s["y_train"], s["y_test"]])
    assert len(y) == n - 5  # too few votes (rows 0-4; row 0 also has the size warning)
    assert s["X_train"].dtype == np.uint8 and s["X_train"].shape[1:] == (3, 8, 8)
    assert np.isnan(y).any() and np.isfinite(y[:, 0]).all()
    assert s["_target_names"] == GZ_TARGETS and s["_interest"] == []


def test_galaxiesml_loader_reads_quoted_keys_and_masks_failed_fits(staged) -> None:
    h5py = pytest.importorskip("h5py")
    d = staged / "galaxiesml"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    n = 64
    for split in ("training", "validation", "testing"):
        with h5py.File(d / f"5x64x64_{split}_with_morphology.hdf5", "w") as f:
            f["image"] = rng.normal(size=(n, 5, 16, 16)).astype("f4")
            f["'specz_redshift'"] = rng.uniform(0.01, 3.0, n)
            f["i_cmodel_mag"] = rng.uniform(17, 24, n)
            hlr = rng.uniform(1, 10, n)
            hlr[:3] = 0.0  # Source Extractor failure
            f["i_half_light_radius"] = hlr
            f["i_sersic_index"] = rng.uniform(0.5, 6, n)
            f["i_ellipticity"] = rng.uniform(0, 0.9, n)
    s = load_dataset("galaxiesml_joint", n_train=48, n_val=32, n_test=32, block=16, seed=0)
    assert s["X_train"].shape == (48, 5, 16, 16)
    assert s["y_val"].shape == (32, 5) and s["_target_names"] == GML_TARGETS
    y = np.concatenate([s["y_train"], s["y_val"], s["y_test"]])
    assert np.isfinite(y[:, :2]).all()
    missing = ~np.isfinite(y[:, 2:])
    assert (missing.all(axis=1) == missing.any(axis=1)).all()
    assert s["_interest"] == [0] and s["_backbone_channels"] == [2, 1, 0]


def test_suite_uses_the_splits_run_all_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    n, d = 300, len(GZ_TARGETS)
    y = rng.uniform(0, 1, size=(n, d)).astype("f4")
    y[rng.random(size=(n, d)) < 0.3] = np.nan
    y[:, 0] = rng.uniform(0, 1, size=n)
    splits = {
        "X_train": rng.integers(0, 255, size=(n, 3, 16, 16), dtype=np.uint8),
        "y_train": y,
        "X_test": rng.integers(0, 255, size=(60, 3, 16, 16), dtype=np.uint8),
        "y_test": y[:60].copy(),
        "_target_names": list(GZ_TARGETS),
        "_interest": [],
        "_backbone_channels": [0, 1, 2],
        "_source_url": "test splits",
    }
    monkeypatch.setenv(METHODS_ENV, _BASELINE)
    rows = ImageJointSuite().run("gz_decals5", SMOKE, splits=splits)
    assert [_short(r) for r in rows] == [_BASELINE]
    row = rows[0]
    assert not row["Notes"].startswith("failed"), row["Notes"]
    assert row["SourceURL"] == "test splits" and row["SyntheticData"] is False
    assert row["NTest"] == 60 and row["NTargets"] == d
    assert np.isfinite(row["NLLMasked"]) and row["NMaskPatterns"] >= 2

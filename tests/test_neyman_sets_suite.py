"""Contracts for the Neyman confidence-set suite and its exact reference constructions."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch
from scipy import stats
from suites.tabular.neyman_sets import (
    BACKGROUND,
    DESIGNS,
    FULL_BUDGET,
    LEVEL_TAGS,
    LEVELS,
    SMOKE_BUDGET,
    UNDER_COVERAGE_MARGIN,
    GaussianMeanSigmaNuisance,
    NeymanSetsSuite,
    _prepare,
    bounded_gaussian_critical_values,
    bounded_gaussian_statistic,
    feldman_cousins_poisson_intervals,
    hull_intervals,
    poisson_critical_values,
    poisson_statistic,
    profile_gaussian_statistic,
)

from harness.runners import HarnessConfig

# Published tables are rounded to two decimals (0.005) and the constructions
# below scan mu in steps of 0.005.
TABLE_TOLERANCE = 0.0101

PER_LEVEL_METRICS = (
    "CoverageMean",
    "CoverageMin",
    "CoverageMaxAbsDev",
    "EndpointMaxAbsDiffVsExact",
    "EndpointMeanAbsDiffVsExact",
    "MeanWidth",
    "EmptySetFrac",
    "BinnedWorstAbsDev",
    "BinnedFlaggedFrac",
    "BinnedMaxAbsDiffVsToys",
    "SmoothFlaggedFrac",
    "SmoothMaxAbsDiffVsToys",
)
EXACT_COVERAGE_METRICS = ("ExactCoverageMin", "ExactCoverageMean", "ExactUnderFrac")
BOUNDED_DESIGNS = ("neyman_bounded_gaussian_mean", "neyman_poisson_background")
LIBRARY_ROWS = (
    "tr_Neyman_LearnedCV",
    "tr_Neyman_KNN",
    "tr_Neyman_KNN_Rescored",
    "tr_Neyman_KNN_Rescored_Conf95",
)
PROVENANCE_KEYS = (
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


@pytest.fixture(scope="module")
def smoke_rows() -> dict[str, dict[str, dict[str, Any]]]:
    """One smoke run per design: ``{design: {method: row}}``."""
    suite = NeymanSetsSuite()
    config = HarnessConfig(seed=0, smoke=True)
    return {
        name: {row["Method"].split("/")[1]: row for row in suite.run(name, config=config)}
        for name in DESIGNS
    }


def test_suite_metadata() -> None:
    suite = NeymanSetsSuite()
    assert suite.name == "neyman_sets"
    assert suite.description
    assert suite.supported_datasets == [
        "neyman_bounded_gaussian_mean",
        "neyman_poisson_background",
        "neyman_gaussian_mean_sigma_nuisance",
    ]
    assert suite.methods() == list(dict.fromkeys(suite.methods()))
    for method in LIBRARY_ROWS:
        assert suite.library_name(method) == "torchregress"
        assert suite.method_notes(method)
    for method in ("exact_FeldmanCousins", "exact_reference", "wilks_asymptotic"):
        assert suite.library_name(method) == "reference"
    for name in DESIGNS:
        assert set(suite.design_methods(name)) <= set(suite.methods())
        # Every torchregress row is on every design, ahead of the references.
        assert suite.design_methods(name)[: len(LIBRARY_ROWS)] == list(LIBRARY_ROWS)
    assert "central_classical" not in suite.design_methods("neyman_gaussian_mean_sigma_nuisance")
    assert "exact_reference" in suite.design_methods("neyman_gaussian_mean_sigma_nuisance")


def test_harness_surface_is_custom_run_only() -> None:
    suite = NeymanSetsSuite()
    config = HarnessConfig(smoke=True)
    with pytest.raises(NotImplementedError):
        suite.fit("tr_Neyman_LearnedCV", {}, config)
    with pytest.raises(NotImplementedError):
        suite.predict("tr_Neyman_LearnedCV", None, np.zeros((1, 1)), config)
    with pytest.raises(NotImplementedError):
        suite.evaluate("tr_Neyman_LearnedCV", {}, np.zeros(1), config)


# ----------------------------------------------------------------------
# Exact constructions against published and closed-form values
# ----------------------------------------------------------------------


def test_bounded_gaussian_construction_reproduces_feldman_cousins_table_x() -> None:
    bank = 0.005 * np.arange(1201)  # mu in [0, 6]
    critical = bounded_gaussian_critical_values(bank, LEVELS)
    x = torch.tensor([[-1.0], [0.0], [1.0], [2.0], [3.0]], dtype=torch.float64)
    statistic = bounded_gaussian_statistic(torch.from_numpy(bank), x).numpy()
    lower, upper, empty = hull_intervals(statistic[..., None] <= critical[None] + 1e-9, bank)
    assert not empty.any()
    # Feldman & Cousins (1998), Table X: (68.27 %, 90 %) intervals per x.
    table = {
        -1.0: ((0.00, 0.27), (0.00, 0.81)),
        0.0: ((0.00, 1.00), (0.00, 1.64)),
        1.0: ((0.24, 2.00), (0.00, 2.64)),
        2.0: ((1.00, 3.00), (0.58, 3.64)),
        3.0: ((2.00, 4.00), (1.37, 4.64)),
    }
    for row, value in enumerate(x[:, 0].tolist()):
        for level in range(2):
            expected = table[value][level]
            assert lower[row, level] == pytest.approx(expected[0], abs=TABLE_TOLERANCE)
            assert upper[row, level] == pytest.approx(expected[1], abs=TABLE_TOLERANCE)


def _bounded_gaussian_cdf(c: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """``P(lambda <= c | mu)`` in closed form.

    For ``x >= 0`` the statistic is ``(x - mu)^2``; for ``x < 0`` it is
    ``mu^2 - 2 x mu``, at most ``c`` when ``x >= (mu^2 - c) / (2 mu)``.
    """
    root = np.sqrt(c)
    positive = stats.norm.cdf(root) - stats.norm.cdf(np.maximum(mu - root, 0.0) - mu)
    with np.errstate(divide="ignore", invalid="ignore"):
        cut = np.where(mu > 0, np.minimum((mu**2 - c) / (2 * mu), 0.0), -np.inf)
    negative = stats.norm.cdf(-mu) - stats.norm.cdf(cut - mu)
    return positive + negative


def test_bounded_gaussian_critical_values_have_nominal_coverage() -> None:
    mu = 0.05 * np.arange(121)
    critical = bounded_gaussian_critical_values(mu, LEVELS, x_step=0.002)
    for j, level in enumerate(LEVELS):
        coverage = _bounded_gaussian_cdf(critical[:, j], mu)
        # Three cells of probability <= 0.4 * 0.002: the last one added and the
        # centre-vs-edge offset at both ends of the acceptance region.
        assert np.abs(coverage - level).max() < 2.5e-3
    # At the bound the statistic is 0 with probability 1/2; far from it, chi2_1.
    at_bound = stats.chi2.ppf((np.asarray(LEVELS) - 0.5) / 0.5, 1)
    np.testing.assert_allclose(critical[0], at_bound, atol=0.02)
    np.testing.assert_allclose(critical[-1], stats.chi2.ppf(np.asarray(LEVELS), 1), atol=0.02)


def test_poisson_construction_reproduces_feldman_cousins_table_iv() -> None:
    mu_grid = 0.005 * np.arange(2801)  # mu in [0, 14]
    lower, upper = feldman_cousins_poisson_intervals(mu_grid, BACKGROUND, (0.90,), scan_step=0.05)
    # Feldman & Cousins (1998), Table IV: 90 % intervals for b = 3.0, n = 1..10.
    table = {
        1: (0.00, 1.88),
        2: (0.00, 3.04),
        3: (0.00, 4.42),
        4: (0.00, 5.60),
        5: (0.00, 6.99),
        6: (0.15, 8.47),
        7: (0.89, 9.53),
        8: (1.51, 10.99),
        9: (1.88, 12.30),
        10: (2.63, 13.50),
    }
    for n, expected in table.items():
        assert lower[n, 0] == pytest.approx(expected[0], abs=TABLE_TOLERANCE)
        assert upper[n, 0] == pytest.approx(expected[1], abs=TABLE_TOLERANCE)


def test_poisson_zero_count_upper_limit_needs_the_published_adjustment() -> None:
    """Table IV gives [0.00, 1.08] for n = 0, b = 3 at 90 %.

    The plain likelihood-ratio ordered construction at b = 3 gives 0.95; the
    tabulated value is the maximum of the plain upper limit over b' >= b
    (attained just above b' = 3.45), the paper's fix for upper limits that
    would otherwise increase with the background.
    """
    mu_grid = 0.005 * np.arange(601)  # mu in [0, 3]
    lower, upper = feldman_cousins_poisson_intervals(mu_grid, BACKGROUND, (0.90,), scan_step=0.01)
    assert lower[0, 0] == 0.0
    assert upper[0, 0] == pytest.approx(1.08, abs=TABLE_TOLERANCE)
    _, plain = feldman_cousins_poisson_intervals(mu_grid, BACKGROUND, (0.90,), adjust=False)
    assert plain[0, 0] == pytest.approx(0.95, abs=TABLE_TOLERANCE)
    # The same scan at other backgrounds of Table IV (n = 0): 1.26 at b = 2, 1.01 at b = 4.
    for background, expected in ((2.0, 1.26), (4.0, 1.01)):
        _, other = feldman_cousins_poisson_intervals(mu_grid, background, (0.90,), scan_step=0.01)
        assert other[0, 0] == pytest.approx(expected, abs=TABLE_TOLERANCE)


def test_poisson_critical_values_cover_at_least_nominally() -> None:
    mu = np.linspace(0.0, 16.0, 641)
    counts = np.arange(81)
    critical = poisson_critical_values(mu, BACKGROUND, LEVELS)
    statistic = poisson_statistic(
        torch.from_numpy(mu), torch.from_numpy(counts.astype(np.float64)).unsqueeze(-1)
    ).numpy()  # [counts, mu]
    probability = stats.poisson.pmf(counts[:, None], mu[None, :] + BACKGROUND)
    for j, level in enumerate(LEVELS):
        coverage = (probability * (statistic <= critical[None, :, j] + 1e-9)).sum(axis=0)
        # Exact sums: never below nominal (discreteness only adds coverage) ...
        assert coverage.min() >= level - 1e-9
        # ... and not trivially wide: the last count added has probability < 0.25.
        assert coverage.max() < level + 0.25
        assert coverage.mean() < level + 0.06


def test_student_t_reference_is_the_exact_threshold_of_the_profile_statistic() -> None:
    design = GaussianMeanSigmaNuisance(FULL_BUDGET)
    n = design.n_observations
    x = design.observations()
    step = design.bank[1] - design.bank[0]
    mu = np.ascontiguousarray(np.broadcast_to(design.bank, (x.shape[0], design.bank.size)))
    statistic = profile_gaussian_statistic(torch.from_numpy(design.bank), x).numpy()
    lower, upper, empty = hull_intervals(design.exact_member(mu, x, statistic), design.bank)
    assert not empty.any()
    mean = x.mean(dim=1).numpy()
    scale = x.std(dim=1).numpy() / math.sqrt(n)
    for j, level in enumerate(LEVELS):
        t_low, t_high = stats.t.interval(level, n - 1, loc=mean, scale=scale)
        # The hull is the outermost bank point inside the interval.
        assert np.all((lower[:, j] >= t_low - 1e-9) & (lower[:, j] <= t_low + step))
        assert np.all((upper[:, j] <= t_high + 1e-9) & (upper[:, j] >= t_high - step))
        # lambda = n log(1 + t^2 / (n - 1)) is increasing in |t|: same set.
        threshold = n * math.log1p(stats.t.ppf(0.5 * (1 + level), n - 1) ** 2 / (n - 1))
        by_statistic = hull_intervals((statistic <= threshold)[..., None], design.bank)
        assert np.abs(by_statistic[0][:, 0] - lower[:, j]).max() <= step + 1e-12
        assert np.abs(by_statistic[1][:, 0] - upper[:, j]).max() <= step + 1e-12
        # Wilks' chi2_1 threshold is smaller: narrower sets, under-coverage.
        assert stats.chi2.ppf(level, 1) < threshold


# ----------------------------------------------------------------------
# Smoke run
# ----------------------------------------------------------------------


@pytest.mark.parametrize("name", list(DESIGNS))
def test_smoke_rows_follow_the_schema(
    name: str, smoke_rows: dict[str, dict[str, dict[str, Any]]]
) -> None:
    suite = NeymanSetsSuite()
    rows = smoke_rows[name]
    assert list(rows) == suite.design_methods(name)
    for method, row in rows.items():
        assert not str(row["Notes"]).startswith(("failed", "skipped")), row["Notes"]
        for key in PROVENANCE_KEYS:
            assert key in row, (method, key)
        assert row["Method"] == f"neyman_sets/{method}"
        assert row["Suite"] == "neyman_sets" and row["Dataset"] == name
        assert row["Library"] == suite.library_name(method)
        assert row["LibraryVersion"]
        # tools/check_provenance.py: the designs are not registry datasets, so a
        # row passes only with SyntheticFallback present and false.
        assert row["SyntheticFallback"] is False
        assert row["train_s"] >= 0.0 and row["eval_s"] >= 0.0
        assert row["ToysPerPoint"] == SMOKE_BUDGET.n_toys
        assert "binomial SE" in row["Notes"]
        for metric in PER_LEVEL_METRICS:
            for tag in LEVEL_TAGS:
                value = row[f"{metric}{tag}"]
                assert np.isfinite(value) and value >= 0.0, (method, metric, tag)
        # Nested levels: the 68.27 % set is inside the 90 % set.
        assert row["MeanWidth68"] <= row["MeanWidth90"]
        assert row["CoverageMean68"] < row["CoverageMean90"]
        # Toy-free coverage on the designs with an outcome sum, and only there.
        for metric in EXACT_COVERAGE_METRICS:
            for tag in LEVEL_TAGS:
                if name in BOUNDED_DESIGNS:
                    assert 0.0 <= row[f"{metric}{tag}"] <= 1.0, (method, metric, tag)
                else:
                    assert f"{metric}{tag}" not in row
        if name in BOUNDED_DESIGNS:
            assert "exact coverage by" in row["Notes"]
    for method in LIBRARY_ROWS:
        assert rows[method]["Library"] == "torchregress"
    for method in LIBRARY_ROWS[1:]:
        assert "neighbours (library default)" in rows[method]["Notes"]


@pytest.mark.parametrize("name", list(DESIGNS))
def test_smoke_exact_reference_covers(
    name: str, smoke_rows: dict[str, dict[str, dict[str, Any]]]
) -> None:
    rows = smoke_rows[name]
    exact = rows["exact_reference" if "exact_reference" in rows else "exact_FeldmanCousins"]
    for level, tag in zip(LEVELS, LEVEL_TAGS):
        assert exact[f"EndpointMaxAbsDiffVsExact{tag}"] == 0.0
        assert exact[f"EmptySetFrac{tag}"] == 0.0
        # The minimum over the grid of true values: 4 binomial standard errors.
        standard_error = math.sqrt(level * (1 - level) / SMOKE_BUDGET.n_toys)
        assert exact[f"CoverageMin{tag}"] >= level - 4 * standard_error
        # The learned set is wired to the same level (a sanity bound for the
        # smoke budget, not an accuracy claim; the row keeps the number).
        learned = rows["tr_Neyman_LearnedCV"]
        assert abs(learned[f"CoverageMean{tag}"] - level) < 0.05


@pytest.mark.parametrize("name", BOUNDED_DESIGNS)
def test_smoke_exact_coverage_columns(
    name: str, smoke_rows: dict[str, dict[str, dict[str, Any]]]
) -> None:
    rows = smoke_rows[name]
    for level, tag in zip(LEVELS, LEVEL_TAGS):
        # The exact construction covers at every bank point: probability sums
        # over the counts (Poisson) and over the cells it was built on (Gaussian).
        exact = rows["exact_FeldmanCousins"]
        assert exact[f"ExactCoverageMin{tag}"] >= level - 1e-9
        assert exact[f"ExactUnderFrac{tag}"] == 0.0
        standard_error = math.sqrt(level * (1 - level) / SMOKE_BUDGET.n_toys)
        for method, row in rows.items():
            assert row[f"ExactCoverageMin{tag}"] <= row[f"ExactCoverageMean{tag}"]
            under = row[f"ExactCoverageMin{tag}"] < level - UNDER_COVERAGE_MARGIN
            assert (row[f"ExactUnderFrac{tag}"] > 0.0) == under, (method, tag)
            # The toy grid is a subset of the bank: its minimum cannot sit below
            # the exact minimum by more than toy noise (4 binomial standard errors).
            floor = row[f"ExactCoverageMin{tag}"] - 4 * standard_error
            assert row[f"CoverageMin{tag}"] >= floor, (method, tag)


def test_smoke_rescored_knn_repairs_poisson_under_coverage(
    smoke_rows: dict[str, dict[str, dict[str, Any]]],
) -> None:
    """Exact (pmf-sum) minimum coverage over mu in [0, 16], 4000 calibration pairs.

    Observed at this budget (seed 0), 68.27 % / 90 %: MLP 0.547 / 0.856, plain
    k-NN 0.547 / 0.840, re-scored 0.659 / 0.877, re-scored with confidence 0.95
    0.667 / 0.898.  The margins asked below are about half the observed gaps
    (0.112 at 68.27 %; 0.021 to the MLP and 0.037 to plain k-NN at 90 %).
    """
    rows = smoke_rows["neyman_poisson_background"]
    rescored = rows["tr_Neyman_KNN_Rescored"]
    certified = rows["tr_Neyman_KNN_Rescored_Conf95"]
    for tag, margin in (("68", 0.05), ("90", 0.01)):
        for pooled in ("tr_Neyman_LearnedCV", "tr_Neyman_KNN"):
            gap = rescored[f"ExactCoverageMin{tag}"] - rows[pooled][f"ExactCoverageMin{tag}"]
            assert gap > margin, (pooled, tag, gap)
            assert rescored[f"ExactUnderFrac{tag}"] < rows[pooled][f"ExactUnderFrac{tag}"]
        # Larger critical values at every mu: coverage and width can only grow.
        assert certified[f"ExactCoverageMin{tag}"] >= rescored[f"ExactCoverageMin{tag}"]
        assert certified[f"ExactUnderFrac{tag}"] <= rescored[f"ExactUnderFrac{tag}"]
        assert certified[f"MeanWidth{tag}"] >= rescored[f"MeanWidth{tag}"]


@pytest.mark.parametrize("name", list(DESIGNS))
def test_confidence_bound_critical_values_are_never_below_the_rescored_ones(name: str) -> None:
    suite = NeymanSetsSuite()
    config = HarnessConfig(seed=0, smoke=True)
    design = DESIGNS[name](SMOKE_BUDGET)
    data = _prepare(design, int(config.seed))
    if design.nuisance is None:
        queries = torch.from_numpy(design.bank).unsqueeze(-1)
    else:  # the grid of true (mu, sigma) and a slice of the calibration parameters
        queries = torch.cat([torch.from_numpy(design.truth_theta), data.calibration_theta[:500]])
    critical = {}
    for method in ("tr_Neyman_KNN_Rescored", "tr_Neyman_KNN_Rescored_Conf95"):
        fitted, _, _ = suite._fit(method, design, data, config)
        critical[method] = fitted.confidence_set.critical_value(queries)
        assert critical[method].shape == (queries.shape[0], len(LEVELS))
        assert bool(torch.isfinite(critical[method]).all())
        # Levels do not cross: the 68.27 % value is at most the 90 % one.
        assert bool((critical[method][:, 0] <= critical[method][:, 1]).all())
    difference = critical["tr_Neyman_KNN_Rescored_Conf95"] - critical["tr_Neyman_KNN_Rescored"]
    assert float(difference.min()) >= 0.0


def test_smoke_known_miscoverage_shows_up(
    smoke_rows: dict[str, dict[str, dict[str, Any]]],
) -> None:
    gaussian = smoke_rows["neyman_bounded_gaussian_mean"]
    poisson = smoke_rows["neyman_poisson_background"]
    nuisance = smoke_rows["neyman_gaussian_mean_sigma_nuisance"]
    # Wilks at the bound mu = 0: coverage 0.5 + 0.5 * 0.6827 = 0.841 instead of 0.683.
    assert gaussian["wilks_asymptotic"]["CoverageMaxAbsDev68"] > 0.10
    # Wilks with five observations: P(|t_4| <= 1.69) = 0.834 instead of 0.90, at
    # every sigma, and torchregress's binned diagnostic flags it.
    wilks = nuisance["wilks_asymptotic"]
    assert wilks["CoverageMean90"] < 0.87
    assert wilks["CoverageMaxAbsDevOverNuisance90"] > 0.03
    assert wilks["BinnedFlaggedFrac90"] > 0.0
    # The truncated central interval is empty for low observations.
    assert gaussian["central_classical"]["EmptySetFrac90"] > 0.0
    assert poisson["central_classical"]["EmptySetFrac90"] > 0.0
    # Only the n = 0 upper limit of the published Poisson table differs from the
    # plain construction at 90 % (1.08 vs 0.95, to the smoke bank step).
    adjustment = poisson["exact_FeldmanCousins"]["EndpointMaxAbsDiffVsUnadjusted90"]
    assert 0.05 < adjustment < 0.20
    for row in nuisance.values():
        assert np.isfinite(row["CoverageMaxAbsDevOverNuisance68"])
        assert "coverage90 by sigma" in row["Notes"]


def test_smoke_run_is_reproducible(smoke_rows: dict[str, dict[str, dict[str, Any]]]) -> None:
    name = "neyman_gaussian_mean_sigma_nuisance"
    again = NeymanSetsSuite().run(name, config=HarnessConfig(seed=0, smoke=True))
    for row in again:
        first = smoke_rows[name][row["Method"].split("/")[1]]
        for metric in PER_LEVEL_METRICS:
            for tag in LEVEL_TAGS:
                assert row[f"{metric}{tag}"] == pytest.approx(first[f"{metric}{tag}"], rel=1e-9)


def test_unknown_design_gives_failed_rows() -> None:
    suite = NeymanSetsSuite()
    rows = suite.run("diabetes", config=HarnessConfig(smoke=True))
    assert len(rows) == len(suite.methods())
    assert all(str(row["Notes"]).startswith("failed: ") for row in rows)

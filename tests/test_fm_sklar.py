"""Sklar rows of fm_multitarget: external quantile-grid marginals + the joint dependence ladder.

A stub engine (least-squares mean, Gaussian quantile grid of the residual spread)
stands in for the foundation models, which are not installed in CI; the real
``fit_grids`` path is smoke-tested in ``tests/test_fm_uq_scenarios.py`` with the
gradient-boosting base.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pytest
import torch
from suites.tabular import _fm_grid as G
from suites.tabular import _fm_sklar as SK

from harness.runners import HarnessConfig

CFG = HarnessConfig(smoke=True, seed=0)
N_FIT, N_CAL, N_TEST, N_DRAWS = 1500, 300, 600, 200
_Z = np.array([NormalDist().inv_cdf(float(t)) for t in G.LEVELS])


def stub_fit_grids(base, X_train, y_train, X_eval, cfg):  # noqa: ANN001, ARG001
    """Least-squares mean + Gaussian quantile grid with the residual spread (correct marginals)."""
    A = np.c_[X_train, np.ones(len(X_train))]
    coef, *_ = np.linalg.lstsq(A, y_train, rcond=None)
    sd = float(np.std(y_train - A @ coef))
    grids = [(np.c_[Xe, np.ones(len(Xe))] @ coef)[:, None] + sd * _Z[None, :] for Xe in X_eval]
    return grids, 0.0


def _problem(rho: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Three linear targets with equicorrelated Gaussian noise (correlation ``rho``)."""
    rng = np.random.default_rng(seed)
    n = N_FIT + N_CAL + N_TEST
    X = rng.normal(size=(n, 4)).astype(np.float32)
    C = np.full((3, 3), rho)
    np.fill_diagonal(C, 1.0)
    e = rng.multivariate_normal(np.zeros(3), C, size=n)
    Y = np.c_[X[:, 0] + 0.5 * e[:, 0], X[:, 1] + 0.5 * e[:, 1], X[:, 2] - X[:, 0] + 0.5 * e[:, 2]]
    return X, Y


def _vs_rows(y: np.ndarray, S: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(y.shape[1], 1)
    dy = np.abs(y[:, iu[0]] - y[:, iu[1]]) ** 0.5
    ds = (np.abs(S[:, :, iu[0]] - S[:, :, iu[1]]) ** 0.5).mean(1)
    return ((dy - ds) ** 2).sum(1)


def _crps_rows(y: np.ndarray, S: np.ndarray) -> np.ndarray:
    first = np.abs(S - y[:, None, :]).mean(1)
    spread = np.abs(S[:, :, None, :] - S[:, None, :, :]).mean((1, 2))
    return (first - 0.5 * spread).mean(1)


@pytest.fixture(scope="module", params=[0.8, 0.0], ids=["correlated", "independent"])
def ladder_run(request: pytest.FixtureRequest) -> dict:
    rho = request.param
    X, Y = _problem(rho)
    fit, test = np.arange(N_FIT), np.arange(N_FIT + N_CAL, len(X))
    engine = SK.GridEngine("stub", CFG, fit_grids=stub_fit_grids)
    z = SK.oof_normal_scores(engine, X[fit], Y[fit], seed=0)
    ladder = SK.fit_ladder(z, X[fit], seed=0, smoke=True)
    grids = engine.fit(X[fit], Y[fit]).predict_grids(X[test])
    out = {"rho": rho, "ladder": ladder, "y": Y[test], "grids": grids}
    for rung in ("Independence", "SchaakeShuffle", "GaussianCopula"):
        pred = SK.sklar_predictive(ladder, rung, grids, X[test])
        torch.manual_seed(1)
        with torch.no_grad():
            S = pred.sample(N_DRAWS).numpy()
            lp = pred.log_prob(SK._t(Y[test])).numpy() if pred.has_density else None
        out[rung] = {"lp": lp, "vs": _vs_rows(Y[test], S), "crps": _crps_rows(Y[test], S)}
    return out


def _paired(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    diff = a - b
    return float(diff.mean()), float(diff.std() / np.sqrt(len(diff)))


def test_gaussian_copula_vs_independence(ladder_run: dict) -> None:
    """Correlated targets: the copula wins on NLL and VS; independent targets: a tie.

    Differences are paired over test rows; "beats" means by more than 3 standard
    errors, "ties" means within 3 standard errors.
    """
    ind, gc = ladder_run["Independence"], ladder_run["GaussianCopula"]
    d_nll, se_nll = _paired(-gc["lp"], -ind["lp"])  # NLL(copula) - NLL(independence)
    d_vs, se_vs = _paired(gc["vs"], ind["vs"])
    if ladder_run["rho"] > 0:
        assert d_nll < -3 * se_nll, (d_nll, se_nll)
        assert d_vs < -3 * se_vs, (d_vs, se_vs)
        assert ladder_run["ladder"].score_corr > 0.3
    else:
        assert abs(d_nll) <= 3 * se_nll, (d_nll, se_nll)
        assert abs(d_vs) <= 3 * se_vs, (d_vs, se_vs)
        assert ladder_run["ladder"].score_corr < 0.1


def test_marginal_crps_is_shared_across_copula_rungs(ladder_run: dict) -> None:
    """Same marginals: exact grid CRPS is one number, sample CRPS agrees within MC noise."""
    exact = np.mean(
        [G.crps(g, ladder_run["y"][:, d]).mean() for d, g in enumerate(ladder_run["grids"])]
    )
    assert np.isfinite(exact)
    ind = ladder_run["Independence"]["crps"]
    for rung in ("SchaakeShuffle", "GaussianCopula"):
        d, se = _paired(ladder_run[rung]["crps"], ind)
        assert abs(d) <= 3 * se + 1e-12, (rung, d, se)


def test_schaake_row_has_no_density(ladder_run: dict) -> None:
    assert ladder_run["SchaakeShuffle"]["lp"] is None
    assert ladder_run["GaussianCopula"]["lp"] is not None


def test_gate_prefers_a_dependence_rung_when_targets_correlate(ladder_run: dict) -> None:
    ladder = ladder_run["ladder"]
    if ladder_run["rho"] > 0:
        assert ladder.chosen != "Independence"
        assert ladder.table["gaussian_copula"] > ladder.table["independence"]
    assert ladder.n_gate == round(SK.GATE_FRACTION * N_FIT)


def test_oof_scores_never_use_their_own_row() -> None:
    """Each fold is predicted by an engine fitted without it (the context excludes the rows)."""
    seen: list[tuple[int, int]] = []

    def recording_fit(base, X_train, y_train, X_eval, cfg):  # noqa: ANN001
        train_ids = {int(v) for v in X_train[:, 0]}
        for Xe in X_eval:
            assert not train_ids & {int(v) for v in Xe[:, 0]}
        seen.append((len(X_train), len(X_eval[0])))
        return stub_fit_grids(base, X_train, y_train, X_eval, cfg)

    rng = np.random.default_rng(0)
    X = np.c_[np.arange(90), rng.normal(size=(90, 2))].astype(np.float32)
    Y = rng.normal(size=(90, 2))
    SK.oof_normal_scores(SK.GridEngine("stub", CFG, fit_grids=recording_fit), X, Y, seed=0)
    assert len(seen) == SK.N_FOLDS * Y.shape[1]
    assert all(n_tr + n_ev == 90 for n_tr, n_ev in seen)


def test_gate_does_not_take_flow_for_marginal_overdispersion() -> None:
    """Independent targets, over-confident marginals: the affine rung absorbs the dispersion.

    The stub grids use 0.6 x the residual spread, so the out-of-fold normal scores have
    variance about 1 / 0.36 = 2.8.  Before the affine rungs the gate took FlowDependence
    here (its marginal drift acts as a recalibration); now the cheapest rung that fixes
    the scale, AffineIndependence, is chosen, and no copula or flow is needed.
    """

    def overconfident_fit_grids(base, X_train, y_train, X_eval, cfg):  # noqa: ANN001
        grids, s = stub_fit_grids(base, X_train, y_train, X_eval, cfg)
        centre = [g[:, [len(G.LEVELS) // 2]] for g in grids]
        return [c + 0.6 * (g - c) for g, c in zip(grids, centre, strict=True)], s

    X, Y = _problem(0.0)
    fit = np.arange(N_FIT)
    engine = SK.GridEngine("stub", CFG, fit_grids=overconfident_fit_grids)
    z = SK.oof_normal_scores(engine, X[fit], Y[fit], seed=0)
    assert z.var(0).min() > 2.0  # the scores really are over-dispersed
    ladder = SK.fit_ladder(z, X[fit], seed=0, smoke=True)
    assert ladder.chosen == "AffineIndependence", (ladder.chosen, ladder.table)
    assert ladder.table["affine_independence"] > ladder.table["independence"] + 0.1
    assert ladder.score_corr < 0.1

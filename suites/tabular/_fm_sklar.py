"""Foundation-model marginals + the ``torchregress.joint`` dependence ladder (``fm_multitarget``).

The thesis under test: keep a per-target model's predictive marginals (a
tabular foundation model, LightGBM quantiles) and add the library's dependence
layer on top.  The marginals are the suite's quantile grids ``q[n, K]`` at
``_fm_grid.LEVELS``, read by ``QuantileMarginals`` (linear CDF between the
knots, exponential tails), so every Sklar row of a base shares *the same*
marginals as that base's ``Indep`` / ``GaussCopula`` rows (up to the tail
convention beyond the 0.002 / 0.998 levels).

Fold scheme (out-of-fold normal scores, never a row in its own context):

* the base is fitted once on the ``fit`` rows (80% of the training rows) for
  the calibration and test grids, as the existing rows do;
* for the dependence stage the ``fit`` rows are cut into ``N_FOLDS = 3``
  folds; for each fold the base is fitted on the other two folds and predicts
  the held fold (for in-context models: the held rows are queries, never part
  of the context).  Cost: ``N_FOLDS`` extra fits per target, each on 2/3 of
  the rows, i.e. about three times the marginal fitting cost;
* the out-of-fold normal scores ``z = Phi^{-1}(F(y | x))`` of 85% of the
  ``fit`` rows train every rung; the other 15% are the held-out gate of
  ``select_dependence``;
* the calibration split (20%) is used only for the conformal regions.

Bases listed in ``TORCHREGRESS_FM_SKLAR_HELDOUT`` (comma-separated, e.g. a
metered API model) skip the extra fits: their dependence stage uses the
normal scores of the first half of the calibration split (held out from the
marginal fit), and the conformal regions use the second half.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torchregress.joint import (
    ConditionalGaussianCopula,
    Dependence,
    FlowDependence,
    GaussianCopula,
    HPDScore,
    IndependenceDependence,
    JointConformal,
    JointPredictive,
    LatentScore,
    MarginalEngine,
    MixtureDependence,
    QuantileMarginals,
    SampleBallScore,
    SampleJoint,
    SchaakeShuffle,
    SklarJoint,
    dependence_error,
    hpd_calibration,
    select_dependence,
)

from harness.runners import HarnessConfig
from suites.tabular import _fm_grid as G

RUNGS = (
    "Independence",
    "AffineIndependence",
    "SchaakeShuffle",
    "GaussianCopula",
    "AffineGaussianCopula",
    "ConditionalGaussianCopula",
    "MixtureDependence",
    "FlowDependence",
)
SELECTED = "LadderSelected"
SKLAR_METHODS = tuple(f"tr_Sklar+{r}" for r in (*RUNGS, SELECTED))
N_FOLDS = 3
GATE_FRACTION = 0.15
ALPHA = 0.1
HELDOUT_ENV = "TORCHREGRESS_FM_SKLAR_HELDOUT"
_F64 = torch.float64


def _t(a: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a), dtype=_F64)


def grid_marginals(grids: list[np.ndarray]) -> QuantileMarginals:
    """``QuantileMarginals`` of per-target grids ``[n, K]`` at ``_fm_grid.LEVELS``."""
    q = np.stack([np.asarray(g, dtype=np.float64) for g in grids], axis=1)  # [n, D, K]
    return QuantileMarginals(_t(G.LEVELS), _t(q))


class GridEngine(MarginalEngine):
    """A ``_fm_grid`` base as a ``MarginalEngine``: one fit per target, quantile grids out.

    ``fit`` stores the training rows; ``predict`` fits the base on them and
    predicts the query rows (an in-context model sees the stored rows as its
    context, never the query rows).
    """

    def __init__(self, base: str, cfg: HarnessConfig, fit_grids: Callable[..., Any] | None = None):
        self.base = base
        self.cfg = cfg
        self._fit_grids = fit_grids or G.fit_grids
        self._x: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self.fit_s = 0.0

    def fit(self, x: Any, y: Any, mask: Any = None) -> GridEngine:
        if mask is not None and not bool(np.asarray(mask).all()):
            raise ValueError("GridEngine needs complete targets")
        self._x, self._y = np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float64)
        return self

    def predict_grids(self, x: Any) -> list[np.ndarray]:
        if self._x is None or self._y is None:
            raise RuntimeError("Call fit() first.")
        grids = []
        for d in range(self._y.shape[1]):
            (g,), s = self._fit_grids(
                self.base, self._x, self._y[:, d], [np.asarray(x, dtype=np.float32)], self.cfg
            )
            grids.append(g)
            self.fit_s += s
        return grids

    def predict(self, x: Any) -> QuantileMarginals:
        return grid_marginals(self.predict_grids(x))


def oof_normal_scores(engine: GridEngine, x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Out-of-fold normal scores ``[n, D]`` (``N_FOLDS`` folds, each predicted from the rest)."""
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(x)), N_FOLDS)
    z = np.empty_like(y, dtype=np.float64)
    for held in folds:
        rest = np.setdiff1d(np.arange(len(x)), held)
        marg = engine.fit(x[rest], y[rest]).predict(x[held])
        z[held] = marg.normal_scores(_t(y[held])).numpy()
    return z


def mean_abs_score_correlation(z: np.ndarray) -> float | None:
    """Mean absolute off-diagonal correlation of normal scores (dependence to gain)."""
    if z.shape[1] < 2:
        return None
    r = np.corrcoef(z.T)
    off = ~np.eye(len(r), dtype=bool)
    return float(np.abs(r[off]).mean())


@dataclass
class Ladder:
    rungs: dict[str, Dependence]
    chosen: str
    table: dict[str, float]
    score_corr: float | None
    mode: str  # "oof" or "heldout"
    n_dep: int
    n_gate: int


def fit_ladder(z: np.ndarray, x: np.ndarray, seed: int, smoke: bool) -> Ladder:
    """Fit every rung on 85% of the scores and gate on the other 15%."""
    rng = np.random.default_rng(seed + 11)
    perm = rng.permutation(len(z))
    n_gate = max(8, round(GATE_FRACTION * len(z)))
    gate, train = perm[:n_gate], perm[n_gate:]
    zt, xt = _t(z[train]), _t(x[train])
    epochs: dict[str, Any] = {"max_epochs": 3} if smoke else {}
    rungs: dict[str, Dependence] = {
        "Independence": IndependenceDependence(),
        "AffineIndependence": IndependenceDependence(affine=True),
        "SchaakeShuffle": SchaakeShuffle(),
        "GaussianCopula": GaussianCopula(),
        "AffineGaussianCopula": GaussianCopula(affine=True),
        "ConditionalGaussianCopula": ConditionalGaussianCopula(seed=seed, **epochs),
        "MixtureDependence": MixtureDependence(seed=seed, **epochs),
        "FlowDependence": FlowDependence(seed=seed, **epochs),
    }
    for rung in rungs.values():
        rung.fit(zt, xt)
    chosen, table = select_dependence(list(rungs.values()), _t(z[gate]), _t(x[gate]))
    name = next(k for k, v in rungs.items() if v is chosen)
    return Ladder(
        rungs,
        name,
        {k: round(v, 4) for k, v in table.items()},
        mean_abs_score_correlation(z),
        "oof",
        len(train),
        len(gate),
    )


def sklar_predictive(
    ladder: Ladder, rung: str, grids: list[np.ndarray], x: np.ndarray
) -> SklarJoint:
    name = ladder.chosen if rung == SELECTED else rung
    dep = ladder.rungs[name]
    return SklarJoint(grid_marginals(grids), dep.predictive(len(x), _t(x)))


def heldout_bases() -> set[str]:
    return {b.strip() for b in os.environ.get(HELDOUT_ENV, "").split(",") if b.strip()}


# ----------------------------------------------------------------- metrics
def default_score(pred: JointPredictive, b_hpd: int, b_ball: int) -> tuple[str, Any]:
    if pred.has_latent:
        return "Latent", LatentScore()
    if pred.has_density:
        return "HPD", HPDScore(b_hpd)
    return "SampleBall", SampleBallScore(b_ball)


def joint_metrics(
    pred_test: JointPredictive,
    y_test: np.ndarray,
    pred_cal: JointPredictive,
    y_cal: np.ndarray,
    q_test: list[np.ndarray],
    n_s: int,
    smoke: bool,
    seed: int,
) -> dict[str, Any]:
    """The metrics every joined row reports, old and new, computed the same way.

    ``_scores`` (ES, VS p = 0.5, sample CRPS, NLL where a density exists, ...)
    on ``n_s`` draws, the exact grid CRPS of the marginals, ``dependence_error``,
    the HPD calibration KS p-value (density rows), and the 90% conformal region
    of the default score calibrated on the calibration rows.
    """
    from suites.tabular.density_parity import _scores
    from suites.tabular.fm_multitarget import ellipsoid_coverage

    yt = _t(y_test)
    torch.manual_seed(seed + 23)
    with torch.no_grad():
        draws = pred_test.sample(n_s)
        lp = lp_s = None
        if pred_test.has_density:
            lp = pred_test.log_prob(yt).numpy()
            lp_s = pred_test.log_prob(draws).numpy()
    S = draws.numpy()
    sc = _scores(y_test, S, np.full(len(y_test), np.nan) if lp is None else lp, lp_s)
    out: dict[str, Any] = {
        **sc,
        "Cov90_ell": ellipsoid_coverage(y_test, S),
        "HasDensity": lp is not None,
    }
    if lp is not None:
        finite = np.isfinite(lp)
        out["NLLNonFiniteFrac"] = float(1.0 - finite.mean())
        out["NLL"] = float(-lp[finite].mean()) if finite.any() else None
        out["NLLSE"] = float(lp[finite].std() / np.sqrt(finite.sum())) if finite.sum() > 1 else None
    out["CRPS_grid"] = float(
        np.mean([G.crps(q_test[d], y_test[:, d]).mean() for d in range(y_test.shape[1])])
    )
    out["DependenceErr"] = (
        float(dependence_error(draws, yt).frobenius) if y_test.shape[1] > 1 else None
    )
    hpd_n, ball_n = (64, 32) if smoke else (256, 64)
    if pred_test.has_density:
        with torch.no_grad():
            out["HPD_KS_p"] = float(
                hpd_calibration(pred_test.hpd_level(yt, n_samples=hpd_n)).p_value
            )
    else:
        out["HPD_KS_p"] = None
    name, score = default_score(pred_test, hpd_n, ball_n)
    region = JointConformal(score, ALPHA).calibrate(pred_cal, _t(y_cal)).region(pred_test)
    with torch.no_grad():
        out["Coverage90_region"] = float(region.contains(yt).double().mean())
        est, se = region.log_volume(64 if smoke else 256)
    finite = torch.isfinite(est)
    out["LogVolume90_region"] = float(est[finite].mean()) if bool(finite.any()) else None
    out["LogVolume90InfFrac"] = float(1.0 - finite.double().mean())
    out["RegionScore"] = name
    out["NCalRegion"] = len(y_cal)
    return out


def sample_predictive(S: np.ndarray) -> SampleJoint:
    """Draws-only predictive of an existing sample-based joined row."""
    return SampleJoint(_t(S))

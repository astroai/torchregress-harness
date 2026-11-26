"""Neyman confidence-set suite: learned critical values vs exact constructions.

Benchmarks ``torchregress.inference.NeymanConfidenceSet`` with a
``CriticalValueRegressor`` (likelihood-free frequentist inference, LF2I: the
critical value of a test statistic is estimated as a function of the parameter
from simulated pairs, by a quantile MLP or by k nearest neighbours) against
exact Neyman constructions on problems where the exact answer is computable
in-suite.  The statistic is the same in every row of a design, minus twice
the log likelihood ratio

    lambda(mu; x) = -2 log [ sup_nu L(x | mu, nu) / sup_{mu', nu} L(x | mu', nu) ],

so rows differ only in the critical value ``C(mu)`` of ``lambda <= C(mu)``.

Designs (generated in-suite, synthetic by design, known truth)
--------------------------------------------------------------
* ``neyman_bounded_gaussian_mean`` - one observation ``x ~ N(mu, 1)`` with the
  physical bound ``mu >= 0`` (Feldman & Cousins 1998, Sec. IV.B / Table X).
  ``mu_best = max(0, x)``; ``mu`` in [0, 6].
* ``neyman_poisson_background`` - ``n ~ Poisson(mu + b)``, known ``b = 3``,
  ``mu >= 0`` (Feldman & Cousins 1998, Sec. IV.A / Table IV); ``mu`` in [0, 16].
* ``neyman_gaussian_mean_sigma_nuisance`` - five observations
  ``x_j ~ N(mu, sigma^2)``; ``mu`` in [-3, 3] is the parameter of interest and
  the scale ``sigma`` in [0.5, 2] is a nuisance parameter that the statistic
  profiles: ``lambda = n log(1 + t^2 / (n - 1))`` with ``t`` the Student
  statistic.

Methods (one row per method per design)
---------------------------------------
- ``tr_Neyman_LearnedCV``: ``CriticalValueRegressor`` (quantile MLP, both
  levels jointly) fitted on simulated pairs ``(theta_i, lambda(mu_i; x_i))``
  with ``theta`` uniform over the ranges above, wrapped in
  ``NeymanConfidenceSet``; coverage through ``contains`` (and ``region`` on a
  one-point bank for toys that share a true value), sets through ``region``
  on a parameter bank.  In the nuisance design the regressor is fitted on the
  full parameter ``theta = (mu, sigma)`` and the set for ``mu`` uses the profile
  construction: ``C`` is evaluated at ``(mu, sigma_hat_mu(x))``, the
  constrained maximum-likelihood scale at each candidate ``mu``, clipped to
  the calibration range of ``sigma`` (outside it the regressor extrapolates).
- ``tr_Neyman_KNN``: the same calibration pairs and construction with
  ``method="knn"`` at the library defaults: the finite-sample quantile of the
  statistics ``lambda(mu_i; x_i)`` of the k nearest calibration parameters.
  Like the MLP it pools statistics evaluated at the neighbours' own
  parameters, so it shares the MLP's two weaknesses: it smooths the sharp
  change of the critical value at the bound, and on counts it cannot follow
  the saw-tooth exact critical value (a whole count drops out of the set).
- ``tr_Neyman_KNN_Rescored``: k-NN with ``statistic_fn`` and the calibration
  observations: the neighbours' observations are re-scored at the query,
  ``lambda(mu; x_i)``, so the reference distribution differs from the exact
  one only through ``p(x | mu_i)`` vs ``p(x | mu)``.  This is the library's
  remedy for the under-coverage of the two rows above on discrete and bounded
  problems; the exact-coverage columns measure it.  In the nuisance design
  the query is ``(mu, sigma)`` and the profile statistic is re-scored at its
  ``mu``; there the neighbours' means differ from the query by an amount
  comparable to the standard error of five observations, so the re-scored
  statistics are non-central and the rows show how much that over-covers a
  statistic that was pivotal to begin with.
- ``tr_Neyman_KNN_Rescored_Conf95``: the same with ``confidence=0.95``, the
  binomial upper confidence bound for the quantile instead of the
  finite-sample order statistic: its critical values are never below the
  re-scored ones, removing the residual under-coverage from the noise of k
  neighbours at the price of wider sets.
- ``exact_FeldmanCousins`` (bounded designs): the unified, likelihood-ratio
  ordered construction.  Gaussian: acceptance regions ranked by
  ``R(x) = L(x | mu) / L(x | mu_best)`` on a fine grid of ``x`` with exact cell
  probabilities.  Poisson: direct ranking of the integers ``n``, followed by
  the adjustment the published tables carry (see Caveats).
- ``exact_reference`` (nuisance design): the Student-t interval
  ``mean +- t_{n-1} s / sqrt(n)``, which is the exact Neyman construction for
  this statistic (its distribution does not depend on ``mu`` or ``sigma``).
- ``wilks_asymptotic``: the ``chi^2_1`` quantile as critical value.  It
  over-covers at the bound (the statistic is 0 with probability 1/2 at
  ``mu = 0``), mis-covers Poisson counts, and under-covers for five
  observations; this is what the learned critical values are meant to fix.
- ``central_classical`` (bounded designs): the classical central interval
  truncated at the bound (``x +- z`` for the Gaussian; Garwood's exact central
  interval minus ``b`` for the Poisson).  It is empty for low observations,
  the defect that motivated the unified construction.

Metrics (suffix ``68`` = 68.27 %, ``90`` = 90 %)
------------------------------------------------
- ``CoverageMean`` / ``CoverageMin`` / ``CoverageMaxAbsDev``: coverage of the
  true parameter from toys at each point of a grid of true parameter values
  (the same toys for every method); mean, minimum and max ``|coverage -
  nominal|`` over the grid.  The toy count and binomial standard error are in
  ``Notes``; a maximum over many grid points exceeds one standard error by
  chance alone.
- ``ExactCoverageMin`` / ``ExactCoverageMean`` / ``ExactUnderFrac`` (bounded
  designs, every row): coverage at every bank point without toys, by sums of
  the Poisson probabilities over ``n``, and for the Gaussian by quadrature
  over the ``x`` cells of the exact construction (membership at the cell
  centre: each acceptance boundary is located to 0.2 * 0.002 in
  probability).  Minimum and mean over the bank, and the fraction of the bank
  more than 0.005 below nominal.  These do not depend on toy noise.
- ``CoverageMaxAbsDevOverNuisance`` (nuisance design): max over the grid of
  ``sigma`` of ``|coverage(sigma) - nominal|``, the coverage pooled over
  ``mu`` at each ``sigma``; the curve itself is in ``Notes``.
- ``EndpointMaxAbsDiffVsExact`` / ``EndpointMeanAbsDiffVsExact``: interval
  endpoints (hull of the accepted bank points) against the exact row over a
  fixed bank of observations, where both sets are non-empty;
  ``EmptySetFrac`` is the fraction of empty sets and ``MeanWidth`` the mean
  hull width over the same observations (0 for an empty set).
- ``EndpointMaxAbsDiffVsUnadjusted`` (Poisson design): the same against the
  construction without the published adjustment.
- ``BinnedWorstAbsDev`` / ``BinnedFlaggedFrac`` / ``BinnedMaxAbsDiffVsToys``
  and ``SmoothFlaggedFrac`` / ``SmoothMaxAbsDiffVsToys``: torchregress's
  ``binned_conditional_coverage`` and ``smooth_conditional_coverage`` run on
  held-out simulated pairs with that row's coverage indicators.  Worst bin
  deviation from nominal, fraction of bins (of the parameter range) whose
  Wilson interval (simultaneous band) excludes nominal, and the largest
  difference between the diagnostic's coverage estimate and the brute-force
  toy coverage (bin averages by the midpoint rule; pointwise for the smooth
  estimate).  They are computed for every row, so the reference rows show
  whether the diagnostics flag the known mis-coverage of Wilks and stay quiet
  on the exact construction.
- ``train_s``: fit time of the critical-value regressor (k-NN rows only
  store the calibration set; reference rows: time to tabulate the exact
  critical values); ``eval_s``: set construction on the observation bank,
  which for the k-NN rows includes the neighbour search (and re-scoring) at
  every bank point.

Caveats
-------
- Sets are evaluated on a parameter bank (step 0.005, smoke 0.025): endpoints
  are known to one step, and the Gaussian exact critical value is tabulated on
  the bank (``x`` cells of 0.002) and interpolated linearly between its points.
- Poisson: coverage of any exact construction exceeds nominal because ``n`` is
  discrete, and the exact critical value is a discontinuous function of
  ``mu`` that a smooth or pooled estimate cannot follow; one whole value of
  ``n`` moves in or out of the acceptance region when the estimate crosses it.
  Only the re-scored k-NN rows estimate the quantile of the statistic at the
  query parameter itself.
- k-NN cost: every distinct query parameter needs a neighbour search over the
  calibration set (and k statistic evaluations when re-scored).  Toys of the
  bounded designs share one query per true value; the held-out pairs and the
  toys of the nuisance design (whose critical value depends on each toy's
  profiled scale) are one query each, which dominates the full-mode run time.
- Poisson: the published Feldman-Cousins tables are not the plain
  construction at a fixed ``b``.  The upper endpoint of the plain construction
  is not monotone in ``b``, and the paper lengthens intervals so that it is
  (Sec. IV.A): at ``b = 3`` the 90 % upper limit for ``n = 0`` is 0.95 from
  the plain construction and 1.08 in Table IV.  ``exact_FeldmanCousins``
  reproduces the tables, ``upper(n; b) = max_{b' >= b} upper_plain(n; b')``
  scanned over ``b' in [b, b + 2]``; the learned and Wilks rows work at fixed
  ``b`` and are also compared with the unadjusted construction.
- The smooth diagnostic is a cubic logistic model: it cannot follow the
  sawtooth coverage of the Poisson design, and ``SmoothMaxAbsDiffVsToys``
  includes that model error.

References
----------
- G. J. Feldman, R. D. Cousins (1998). Unified approach to the classical
  statistical analysis of small signals. Phys. Rev. D 57, 3873.
  https://arxiv.org/abs/physics/9711021
- N. Dalmasso, L. Masserano, D. Zhao, R. Izbicki, A. B. Lee (2024).
  Likelihood-free frequentist inference: bridging classical statistics and
  machine learning for reliable simulator-based inference. Electronic Journal
  of Statistics. https://arxiv.org/abs/2107.03920
- F. Garwood (1936). Fiducial limits for the Poisson distribution.
  Biometrika 28, 437.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import torch
from scipy import stats
from torch import Tensor
from torchregress.inference import (
    BinnedCoverage,
    CriticalValueRegressor,
    NeymanConfidenceSet,
    SmoothCoverage,
    binned_conditional_coverage,
    smooth_conditional_coverage,
)

from harness.devices import current_device
from harness.runners import HarnessConfig, HarnessRunner

LEVELS: tuple[float, ...] = (0.6827, 0.90)
LEVEL_TAGS: tuple[str, ...] = ("68", "90")
BACKGROUND = 3.0
N_OBSERVATIONS = 5  # observations per dataset in the nuisance design

# Counts carried by the Poisson constructions (mean <= 21: the tail is < 1e-20).
_N_COUNTS = 81
# Float guard of the exact membership tests `lambda <= C`.
_GUARD = 1e-9

# Coverage more than this far below nominal counts as under-coverage in the
# exact-coverage columns.
UNDER_COVERAGE_MARGIN = 0.005
# Outcomes per membership call in the exact-coverage quadrature.
_OUTCOME_CHUNK = 4096

# k-NN rows: re-score the neighbours' observations at the query parameter, and
# the confidence of the binomial upper bound on the quantile (None: the
# finite-sample order statistic).
_KNN_ROWS: dict[str, tuple[bool, float | None]] = {
    "tr_Neyman_KNN": (False, None),
    "tr_Neyman_KNN_Rescored": (True, None),
    "tr_Neyman_KNN_Rescored_Conf95": (True, 0.95),
}
_LIBRARY_METHODS = ["tr_Neyman_LearnedCV", *_KNN_ROWS]

_METHODS = [
    *_LIBRARY_METHODS,
    "exact_FeldmanCousins",
    "exact_reference",
    "wilks_asymptotic",
    "central_classical",
]


@dataclass(frozen=True)
class Budget:
    """Simulation and resolution budget of one run."""

    n_calibration: int
    n_diagnostic: int
    n_toys: int
    bins: int  # diagnostic bins of the parameter of interest (no-nuisance designs)
    points_per_bin: int
    bins_with_nuisance: tuple[int, int]  # (interest, nuisance) bins of the nuisance design
    points_per_bin_with_nuisance: int
    bank_step: float
    x_step: float
    background_scan_step: float
    max_epochs: int
    patience: int
    observation_stride: int  # thinning of the observation bank


FULL_BUDGET = Budget(
    n_calibration=100_000,
    n_diagnostic=100_000,
    n_toys=10_000,  # binomial SE 0.47 % at 68.27 %, 0.30 % at 90 %
    bins=10,
    points_per_bin=4,
    bins_with_nuisance=(5, 4),
    points_per_bin_with_nuisance=2,
    bank_step=0.005,
    x_step=0.002,
    background_scan_step=0.01,
    max_epochs=300,
    patience=25,
    observation_stride=1,
)
SMOKE_BUDGET = Budget(
    n_calibration=4_000,
    n_diagnostic=2_000,
    n_toys=400,
    bins=4,
    points_per_bin=2,
    bins_with_nuisance=(2, 2),
    points_per_bin_with_nuisance=2,
    bank_step=0.025,
    x_step=0.002,  # as in full mode: the exact-coverage quadrature shares these cells
    background_scan_step=0.05,
    max_epochs=60,
    patience=15,
    observation_stride=4,
)


# ----------------------------------------------------------------------
# Statistics: -2 log likelihood ratio, [n, K] for observations x [n, d] and
# candidate parameters mu [K] (shared) or [n, K] (per row)
# ----------------------------------------------------------------------


def bounded_gaussian_statistic(mu: Tensor, x: Tensor) -> Tensor:
    """``(x - mu)^2 - (x - max(x, 0))^2`` for ``x ~ N(mu, 1)``, ``mu >= 0``."""
    obs = x[:, :1]
    return ((obs - mu) ** 2 - obs.clamp(max=0.0) ** 2).clamp_min(0.0)


def poisson_statistic(mu: Tensor, x: Tensor, background: float = BACKGROUND) -> Tensor:
    """``2 [(s - s_best) + n log(s_best / s)]``, ``s = mu + b``, ``s_best = max(n, b)``."""
    counts = x[:, :1]
    mean = mu + background
    best = counts.clamp_min(background)
    return (2.0 * ((mean - best) + counts * torch.log(best / mean))).clamp_min(0.0)


def _mean_and_mle_variance(x: Tensor) -> tuple[Tensor, Tensor]:
    mean = x.mean(dim=1, keepdim=True)
    return mean, ((x - mean) ** 2).mean(dim=1, keepdim=True)


def profile_gaussian_statistic(mu: Tensor, x: Tensor) -> Tensor:
    """Profile statistic for the mean of ``N(mu, sigma^2)``: ``n log(sigma_hat_mu^2 / sigma_hat^2)``."""
    mean, variance = _mean_and_mle_variance(x)
    return x.shape[1] * torch.log1p((mean - mu) ** 2 / variance)


def profiled_scale(mu: Tensor, x: Tensor) -> Tensor:
    """Constrained maximum-likelihood scale ``sigma_hat_mu(x)`` at each candidate mean."""
    mean, variance = _mean_and_mle_variance(x)
    return torch.sqrt(variance + (mean - mu) ** 2)


# ----------------------------------------------------------------------
# Exact constructions
# ----------------------------------------------------------------------


def _ranked_critical_values(
    statistic: np.ndarray, probability: np.ndarray, levels: tuple[float, ...]
) -> np.ndarray:
    """Likelihood-ratio ordering: add outcomes by increasing statistic until the level is reached.

    ``statistic`` and ``probability`` are ``[M, outcomes]``; returns the
    statistic of the last outcome added, ``[M, L]``.
    """
    order = np.argsort(statistic, axis=1, kind="stable")
    ranked = np.take_along_axis(statistic, order, axis=1)
    cumulative = np.cumsum(np.take_along_axis(probability, order, axis=1), axis=1)
    rows = np.arange(statistic.shape[0])
    out = np.empty((statistic.shape[0], len(levels)))
    for j, level in enumerate(levels):
        # 1e-12: rounding of the cumulative sum, not a tolerance on the level.
        index = np.minimum((cumulative < level - 1e-12).sum(axis=1), statistic.shape[1] - 1)
        out[:, j] = ranked[rows, index]
    return out


def _gaussian_cell_edges(mu: np.ndarray, x_step: float, pad: float = 8.0) -> np.ndarray:
    """Edges of the ``x`` cells that carry the Gaussian constructions for means ``mu``."""
    return np.arange(mu.min() - pad, mu.max() + pad + x_step, x_step)


def bounded_gaussian_critical_values(
    mu: np.ndarray,
    levels: tuple[float, ...] = LEVELS,
    *,
    x_step: float = 0.002,
    pad: float = 8.0,
) -> np.ndarray:
    """Exact critical values ``[M, L]`` of the bounded-Gaussian statistic.

    The Feldman-Cousins construction on a grid of ``x``: cells of width
    ``x_step`` carry their exact normal probability and are ranked by the
    likelihood ratio at the cell centre.
    """
    mu = np.asarray(mu, dtype=np.float64).reshape(-1)
    edges = _gaussian_cell_edges(mu, x_step, pad)
    centres = torch.from_numpy(0.5 * (edges[:-1] + edges[1:])).unsqueeze(-1)
    out = np.empty((mu.size, len(levels)))
    for start in range(0, mu.size, 128):
        chunk = mu[start : start + 128]
        probability = np.diff(stats.norm.cdf(edges[None, :] - chunk[:, None]), axis=1)
        statistic = bounded_gaussian_statistic(torch.from_numpy(chunk), centres).numpy().T
        out[start : start + chunk.size] = _ranked_critical_values(statistic, probability, levels)
    return out


def poisson_critical_values(
    mu: np.ndarray,
    background: float = BACKGROUND,
    levels: tuple[float, ...] = LEVELS,
) -> np.ndarray:
    """Exact critical values ``[M, L]`` of the Poisson statistic at a fixed background."""
    mu = np.asarray(mu, dtype=np.float64).reshape(-1)
    counts = np.arange(_N_COUNTS)
    counts_t = torch.from_numpy(counts.astype(np.float64)).unsqueeze(-1)
    out = np.empty((mu.size, len(levels)))
    for start in range(0, mu.size, 20_000):
        chunk = mu[start : start + 20_000]
        probability = stats.poisson.pmf(counts[None, :], chunk[:, None] + background)
        statistic = poisson_statistic(torch.from_numpy(chunk), counts_t, background).numpy().T
        out[start : start + chunk.size] = _ranked_critical_values(statistic, probability, levels)
    return out


def hull_intervals(
    masks: np.ndarray, bank: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lower and upper accepted bank point per row and level, and the empty-set flag.

    ``masks`` is ``[N, K, L]``; the endpoints are ``nan`` for an empty set.
    """
    nonempty = masks.any(axis=1)
    first = masks.argmax(axis=1)
    last = masks.shape[1] - 1 - masks[:, ::-1].argmax(axis=1)
    lower = np.where(nonempty, bank[first], np.nan)
    upper = np.where(nonempty, bank[last], np.nan)
    return lower, upper, ~nonempty


def feldman_cousins_poisson_intervals(
    mu_grid: np.ndarray,
    background: float = BACKGROUND,
    levels: tuple[float, ...] = LEVELS,
    *,
    adjust: bool = True,
    scan_width: float = 2.0,
    scan_step: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Feldman-Cousins intervals ``(lower, upper)``, each ``[_N_COUNTS, L]``, on ``mu_grid``.

    ``adjust=False`` is the plain likelihood-ratio ordered construction at
    ``background``.  ``adjust=True`` adds the step behind the published
    tables: the upper endpoint is made non-increasing in the background,
    ``upper(n; b) = max_{b' >= b} upper_plain(n; b')``, scanned over
    ``b' = b + scan_step, ..., b + scan_width``.  Endpoints are ``nan`` where
    ``n`` is never accepted on the grid.
    """
    mu_grid = np.asarray(mu_grid, dtype=np.float64).reshape(-1)
    counts_t = torch.arange(_N_COUNTS, dtype=torch.float64).unsqueeze(-1)

    def plain(b: float) -> tuple[np.ndarray, np.ndarray]:
        critical = poisson_critical_values(mu_grid, b, levels)
        statistic = poisson_statistic(torch.from_numpy(mu_grid), counts_t, b).numpy()
        lower, upper, _ = hull_intervals(statistic[:, :, None] <= critical[None] + _GUARD, mu_grid)
        return lower, upper

    lower, upper = plain(background)
    if adjust:
        for k in range(1, int(round(scan_width / scan_step)) + 1):
            upper = np.fmax(upper, plain(background + k * scan_step)[1])
    return lower, upper


# ----------------------------------------------------------------------
# Designs
# ----------------------------------------------------------------------


def _axis(
    low: float, high: float, bins: int, points_per_bin: int, target_step: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parameter bank, indices of the truth grid in it, and diagnostic bin edges.

    The truth grid is the midpoints of ``points_per_bin`` equal cells per bin
    (a midpoint rule for the bin-averaged coverage); the bank step divides the
    half cell, so every truth point is a bank point.
    """
    cells = bins * points_per_bin
    half = (high - low) / (2 * cells)
    refine = max(1, int(round(half / target_step)))
    bank = low + (half / refine) * np.arange(2 * cells * refine + 1)
    truth_index = refine * (2 * np.arange(cells) + 1)
    return bank, truth_index, np.linspace(low, high, bins + 1)


class NeymanDesign:
    """A simulator ``p(x | mu[, sigma])`` with its statistic and exact references."""

    name: str = ""
    interest: tuple[float, float] = (0.0, 1.0)
    nuisance: tuple[float, float] | None = None
    bounded: bool = False  # physical bound at interest[0]
    exact_method: str = "exact_reference"
    has_central: bool = False

    def __init__(self, budget: Budget) -> None:
        self.budget = budget
        if self.nuisance is None:
            bins, per_bin = budget.bins, budget.points_per_bin
        else:
            bins, per_bin = budget.bins_with_nuisance[0], budget.points_per_bin_with_nuisance
        self.bank, truth_index, edges = _axis(*self.interest, bins, per_bin, budget.bank_step)
        mu = self.bank[truth_index]
        self.bin_edges: list[np.ndarray] = [edges]
        if self.nuisance is None:
            quadrature = np.ones(mu.size, dtype=bool)
            if self.bounded:  # the bound itself: a truth point outside the midpoint rule
                mu = np.concatenate([self.bank[:1], mu])
                quadrature = np.concatenate([[False], quadrature])
            self.truth_theta = mu[:, None]
        else:
            low, high = self.nuisance
            cells = budget.bins_with_nuisance[1] * per_bin
            sigma = low + (high - low) * (np.arange(cells) + 0.5) / cells
            self.truth_theta = np.stack(
                [np.repeat(mu, sigma.size), np.tile(sigma, mu.size)], axis=1
            )
            quadrature = np.ones(len(self.truth_theta), dtype=bool)
            self.bin_edges.append(np.linspace(low, high, budget.bins_with_nuisance[1] + 1))
        self.truth_quadrature = quadrature
        self.exact_setup_s = 0.0

    @property
    def n_parameters(self) -> int:
        return 1 if self.nuisance is None else 2

    @classmethod
    def method_names(cls) -> list[str]:
        """The methods that have a row on this design."""
        out = [*_LIBRARY_METHODS, cls.exact_method, "wilks_asymptotic"]
        return out + ["central_classical"] if cls.has_central else out

    # -- model ----------------------------------------------------------
    def draw_theta(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Parameters uniform over the calibration ranges, ``[n, P]``."""
        ranges = [self.interest] if self.nuisance is None else [self.interest, self.nuisance]
        return np.stack([rng.uniform(low, high, size=n) for low, high in ranges], axis=1)

    def simulate(self, rng: np.random.Generator, theta: np.ndarray) -> Tensor:
        raise NotImplementedError

    def statistic(self, mu: Tensor, x: Tensor) -> Tensor:
        raise NotImplementedError

    def statistic_fn(self, theta_bank: Tensor, x: Tensor) -> Tensor:
        """The statistic in the signature of ``NeymanConfidenceSet.region``.

        Also the ``statistic_fn`` of the re-scored k-NN regressor, which calls
        it with one candidate per row, ``theta_bank [n, 1, P]``.
        """
        return self.statistic(theta_bank[..., 0], x)

    def regressor_inputs(self, mu: Tensor, x: Tensor) -> Tensor:
        """Where the learned critical value is evaluated for candidates ``mu [n, K]``: ``[n, K, P]``."""
        return mu.unsqueeze(-1)

    def observations(self) -> Tensor:
        raise NotImplementedError

    def outcome_chunks(self) -> Iterator[tuple[Tensor, np.ndarray]]:
        """Outcomes ``x [m, 1]`` and their probability ``[m, K]`` at each bank point.

        Summing ``probability * membership`` over all chunks gives the coverage
        at every bank point without toys.  Empty where no such sum is set up.
        """
        return iter(())

    # -- references -----------------------------------------------------
    def prepare_exact(self) -> None:
        """Tabulate whatever the exact construction needs."""

    def exact_member(self, mu: np.ndarray, x: Tensor, statistic: np.ndarray) -> np.ndarray:
        """Exact-construction membership ``[n, K, L]`` of candidates ``mu [n, K]``."""
        raise NotImplementedError

    def central_member(self, mu: np.ndarray, x: Tensor) -> np.ndarray:
        raise NotImplementedError


class BoundedGaussianMean(NeymanDesign):
    name = "neyman_bounded_gaussian_mean"
    interest = (0.0, 6.0)
    bounded = True
    exact_method = "exact_FeldmanCousins"
    has_central = True

    def simulate(self, rng: np.random.Generator, theta: np.ndarray) -> Tensor:
        return torch.from_numpy(theta[:, :1] + rng.standard_normal((len(theta), 1)))

    def statistic(self, mu: Tensor, x: Tensor) -> Tensor:
        return bounded_gaussian_statistic(mu, x)

    def observations(self) -> Tensor:
        # x = 4 keeps the 90 % upper limit (5.64) inside the bank.
        x = -3.0 + 0.05 * np.arange(141)
        return torch.from_numpy(x[:: self.budget.observation_stride]).unsqueeze(-1)

    def outcome_chunks(self) -> Iterator[tuple[Tensor, np.ndarray]]:
        # The cells of the exact construction, membership at the cell centre:
        # each boundary of an acceptance region is located to half a cell
        # (probability <= 0.2 * x_step).
        edges = _gaussian_cell_edges(self.bank, self.budget.x_step)
        for start in range(0, edges.size - 1, _OUTCOME_CHUNK):
            part = edges[start : start + _OUTCOME_CHUNK + 1]
            probability = np.diff(stats.norm.cdf(part[:, None] - self.bank[None, :]), axis=0)
            yield torch.from_numpy(0.5 * (part[:-1] + part[1:])).unsqueeze(-1), probability

    def prepare_exact(self) -> None:
        self._critical = bounded_gaussian_critical_values(
            self.bank, LEVELS, x_step=self.budget.x_step
        )

    def exact_member(self, mu: np.ndarray, x: Tensor, statistic: np.ndarray) -> np.ndarray:
        critical = np.stack(
            [np.interp(mu, self.bank, self._critical[:, j]) for j in range(len(LEVELS))], axis=-1
        )
        return statistic[..., None] <= critical + _GUARD

    def central_member(self, mu: np.ndarray, x: Tensor) -> np.ndarray:
        z = stats.norm.ppf(0.5 * (1.0 + np.asarray(LEVELS)))
        return np.abs(mu - x[:, :1].numpy())[..., None] <= z


class PoissonBackground(NeymanDesign):
    name = "neyman_poisson_background"
    interest = (0.0, 16.0)
    bounded = True
    exact_method = "exact_FeldmanCousins"
    has_central = True
    background = BACKGROUND

    def simulate(self, rng: np.random.Generator, theta: np.ndarray) -> Tensor:
        return torch.from_numpy(rng.poisson(theta[:, :1] + self.background).astype(np.float64))

    def statistic(self, mu: Tensor, x: Tensor) -> Tensor:
        return poisson_statistic(mu, x, self.background)

    def observations(self) -> Tensor:
        # n = 10 keeps the 90 % upper limit (13.50) inside the bank.
        return torch.arange(11, dtype=torch.float64).unsqueeze(-1)

    def outcome_chunks(self) -> Iterator[tuple[Tensor, np.ndarray]]:
        counts = np.arange(_N_COUNTS)
        probability = stats.poisson.pmf(counts[:, None], self.bank[None, :] + self.background)
        yield torch.from_numpy(counts.astype(np.float64)).unsqueeze(-1), probability

    def prepare_exact(self) -> None:
        lower, upper = feldman_cousins_poisson_intervals(
            self.bank,
            self.background,
            LEVELS,
            adjust=True,
            scan_step=self.budget.background_scan_step,
        )
        # Row _N_COUNTS (all nan) serves counts beyond the table: no lengthening there.
        nan_row = np.full((1, len(LEVELS)), np.nan)
        self._lower = np.concatenate([lower, nan_row])
        self._upper = np.concatenate([upper, nan_row])

    def exact_member(
        self, mu: np.ndarray, x: Tensor, statistic: np.ndarray, *, adjusted: bool = True
    ) -> np.ndarray:
        values, inverse = np.unique(mu, return_inverse=True)
        critical = poisson_critical_values(values, self.background, LEVELS)
        member = statistic[..., None] <= critical[inverse.reshape(mu.shape)] + _GUARD
        if adjusted:
            row = np.clip(x[:, 0].numpy().astype(np.int64), 0, _N_COUNTS)
            lower, upper = self._lower[row][:, None, :], self._upper[row][:, None, :]
            with np.errstate(invalid="ignore"):
                member = member | ((mu[..., None] >= lower) & (mu[..., None] <= upper))
        return member

    def central_member(self, mu: np.ndarray, x: Tensor) -> np.ndarray:
        counts = x[:, :1].numpy()
        tail = 0.5 * (1.0 - np.asarray(LEVELS))
        mean = (mu + self.background)[..., None]
        # Garwood limits of the mean; for n = 0 the lower limit is 0 (scipy gives
        # nan at zero degrees of freedom).
        lower = 0.5 * stats.chi2.ppf(tail, 2.0 * counts[..., None])
        upper = 0.5 * stats.chi2.ppf(1.0 - tail, 2.0 * counts[..., None] + 2.0)
        return (mean >= np.nan_to_num(lower)) & (mean <= upper)


class GaussianMeanSigmaNuisance(NeymanDesign):
    name = "neyman_gaussian_mean_sigma_nuisance"
    interest = (-3.0, 3.0)
    nuisance = (0.5, 2.0)
    exact_method = "exact_reference"
    n_observations = N_OBSERVATIONS

    def simulate(self, rng: np.random.Generator, theta: np.ndarray) -> Tensor:
        noise = rng.standard_normal((len(theta), self.n_observations))
        return torch.from_numpy(theta[:, :1] + theta[:, 1:2] * noise)

    def statistic(self, mu: Tensor, x: Tensor) -> Tensor:
        return profile_gaussian_statistic(mu, x)

    def regressor_inputs(self, mu: Tensor, x: Tensor) -> Tensor:
        assert self.nuisance is not None
        return torch.stack([mu, profiled_scale(mu, x).clamp(*self.nuisance)], dim=-1)

    def observations(self) -> Tensor:
        # Datasets mean + s * pattern on a grid of (mean, s); the widest exact
        # 90 % interval (1.2 + 0.953 * 1.5) stays inside the bank.
        pattern = np.array([-1.3, -0.4, 0.1, 0.5, 1.1])
        pattern = (pattern - pattern.mean()) / pattern.std(ddof=1)
        stride = self.budget.observation_stride
        means = np.linspace(-1.2, 1.2, 9)[::stride]
        scales = np.linspace(0.6, 1.5, 7)[:: max(1, stride // 2)]
        grid = np.stack([np.repeat(means, scales.size), np.tile(scales, means.size)], axis=1)
        return torch.from_numpy(grid[:, :1] + grid[:, 1:2] * pattern[None, :])

    def exact_member(self, mu: np.ndarray, x: Tensor, statistic: np.ndarray) -> np.ndarray:
        n = self.n_observations
        mean = x.mean(dim=1, keepdim=True).numpy()
        half = (
            stats.t.ppf(0.5 * (1.0 + np.asarray(LEVELS)), n - 1)
            * x.std(dim=1, keepdim=True).numpy()[..., None]  # unbiased s, [n, 1, 1]
            / math.sqrt(n)
        )
        return np.abs(mu - mean)[..., None] <= half


DESIGNS: dict[str, type[NeymanDesign]] = {
    design.name: design
    for design in (BoundedGaussianMean, PoissonBackground, GaussianMeanSigmaNuisance)
}


# ----------------------------------------------------------------------
# Methods: coverage indicators at the true parameter and sets on a bank
# ----------------------------------------------------------------------


class _ReferenceMethod:
    """Exact, Wilks or central membership, independent of torchregress."""

    def __init__(self, design: NeymanDesign, kind: str) -> None:
        self.design = design
        self.kind = kind

    def member(self, mu: np.ndarray, x: Tensor) -> np.ndarray:
        """Membership ``[n, K, L]`` of candidates ``mu [n, K]``."""
        if self.kind == "central":
            return self.design.central_member(mu, x)
        statistic = self.design.statistic(torch.from_numpy(mu), x).numpy()
        if self.kind == "wilks":
            return statistic[..., None] <= stats.chi2.ppf(np.asarray(LEVELS), 1)
        if self.kind == "unadjusted":
            assert isinstance(self.design, PoissonBackground)
            return self.design.exact_member(mu, x, statistic, adjusted=False)
        return self.design.exact_member(mu, x, statistic)

    def covered(self, mu: np.ndarray, x: Tensor) -> np.ndarray:
        """Coverage indicators ``[n, L]`` of the true ``mu [n]`` of each row."""
        return self.member(np.ascontiguousarray(mu[:, None]), x)[:, 0]

    def covered_at(self, point: np.ndarray, x: Tensor) -> np.ndarray:
        """The same for toys ``x`` that share one true parameter ``point [P]``."""
        return self.covered(np.full(x.shape[0], point[0]), x)

    def sets(self, bank: np.ndarray, x: Tensor) -> np.ndarray:
        return self.member(np.ascontiguousarray(np.broadcast_to(bank, (x.shape[0], bank.size))), x)


class _LearnedMethod:
    """torchregress ``NeymanConfidenceSet`` around a fitted ``CriticalValueRegressor``."""

    def __init__(self, design: NeymanDesign, confidence_set: NeymanConfidenceSet) -> None:
        self.design = design
        self.confidence_set = confidence_set

    def covered(self, mu: np.ndarray, x: Tensor) -> np.ndarray:
        candidates = torch.from_numpy(np.ascontiguousarray(mu)).unsqueeze(-1)  # [n, 1]
        statistic = self.design.statistic(candidates, x)[:, 0]
        theta = self.design.regressor_inputs(candidates, x)[:, 0]  # [n, P]
        return self.confidence_set.contains(statistic, theta).numpy()

    def covered_at(self, point: np.ndarray, x: Tensor) -> np.ndarray:
        if self.design.nuisance is not None:  # C depends on each toy's profiled nuisance
            return self.covered(np.full(x.shape[0], point[0]), x)
        # A shared one-point bank: the critical value is predicted once for all
        # toys (a k-NN prediction per toy would repeat the same neighbour search).
        bank = torch.from_numpy(point[:1].copy()).unsqueeze(-1)  # [1, 1]
        return self.confidence_set.region(self.design.statistic_fn, bank, x)[:, 0].numpy()

    def sets(self, bank: np.ndarray, x: Tensor) -> np.ndarray:
        candidates = torch.from_numpy(bank)
        if self.design.nuisance is None:
            theta_bank = candidates.unsqueeze(-1)  # shared [K, 1]
        else:  # per-row bank [n, K, 2]: the profiled nuisance depends on the observation
            theta_bank = self.design.regressor_inputs(candidates.expand(x.shape[0], -1), x)
        masks = self.confidence_set.region(self.design.statistic_fn, theta_bank, x, chunk_size=64)
        return masks.numpy()


@dataclass
class _Data:
    """Everything simulated once per design and shared by its rows."""

    calibration_theta: Tensor
    calibration_x: Tensor
    calibration_statistic: Tensor
    diagnostic_theta: np.ndarray
    diagnostic_x: Tensor
    toys: list[Tensor]
    observations: Tensor
    exact_lower: np.ndarray
    exact_upper: np.ndarray
    unadjusted_lower: np.ndarray | None = None
    unadjusted_upper: np.ndarray | None = None


def _prepare(design: NeymanDesign, seed: int) -> _Data:
    budget = design.budget
    index = list(DESIGNS).index(design.name)
    calibration_rng, diagnostic_rng, toy_rng = (
        np.random.default_rng([seed, index, stream]) for stream in range(3)
    )
    theta = design.draw_theta(calibration_rng, budget.n_calibration)
    x = design.simulate(calibration_rng, theta)
    statistic = design.statistic(torch.from_numpy(theta[:, :1]), x)[:, 0]
    diagnostic_theta = design.draw_theta(diagnostic_rng, budget.n_diagnostic)
    toys = [
        design.simulate(toy_rng, np.broadcast_to(point, (budget.n_toys, point.size)))
        for point in design.truth_theta
    ]
    t0 = perf_counter()
    design.prepare_exact()
    design.exact_setup_s = perf_counter() - t0
    observations = design.observations()
    data = _Data(
        calibration_theta=torch.from_numpy(theta),
        calibration_x=x,
        calibration_statistic=statistic,
        diagnostic_theta=diagnostic_theta,
        diagnostic_x=design.simulate(diagnostic_rng, diagnostic_theta),
        toys=toys,
        observations=observations,
        exact_lower=np.empty(0),
        exact_upper=np.empty(0),
    )
    exact = _ReferenceMethod(design, "exact").sets(design.bank, observations)
    data.exact_lower, data.exact_upper, _ = hull_intervals(exact, design.bank)
    if isinstance(design, PoissonBackground):
        plain = _ReferenceMethod(design, "unadjusted").sets(design.bank, observations)
        data.unadjusted_lower, data.unadjusted_upper, _ = hull_intervals(plain, design.bank)
    return data


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------


def _endpoint_differences(
    lower: np.ndarray, upper: np.ndarray, ref_lower: np.ndarray, ref_upper: np.ndarray
) -> tuple[float, float]:
    """Max and mean ``|endpoint - reference|`` over rows where both sets are non-empty."""
    both = np.isfinite(lower) & np.isfinite(ref_lower)
    if not both.any():
        return float("nan"), float("nan")
    diff = np.concatenate([np.abs(lower - ref_lower)[both], np.abs(upper - ref_upper)[both]])
    return float(diff.max()), float(diff.mean())


def _toy_bin_average(design: NeymanDesign, coverage: np.ndarray, parameter: int) -> np.ndarray:
    """Toy coverage averaged over the truth points of each diagnostic bin (midpoint rule)."""
    edges = design.bin_edges[parameter]
    keep = design.truth_quadrature
    index = np.clip(
        np.searchsorted(edges, design.truth_theta[keep, parameter], side="right") - 1,
        0,
        edges.size - 2,
    )
    return np.array([coverage[keep][index == b].mean() for b in range(edges.size - 1)])


def _diagnostics(
    design: NeymanDesign, data: _Data, covered: np.ndarray, toy_coverage: np.ndarray
) -> dict[str, float]:
    """torchregress conditional-coverage diagnostics against the brute-force toy coverage."""
    theta = torch.from_numpy(data.diagnostic_theta)
    edges = [torch.from_numpy(e) for e in design.bin_edges]
    quadrature = torch.from_numpy(design.truth_theta[design.truth_quadrature])
    out: dict[str, float] = {}
    for j, (level, tag) in enumerate(zip(LEVELS, LEVEL_TAGS)):
        indicator = torch.from_numpy(np.ascontiguousarray(covered[:, j]))
        binned: list[BinnedCoverage] = binned_conditional_coverage(
            theta, indicator, nominal=level, bins=edges
        )
        estimate = np.concatenate([b.coverage.numpy() for b in binned])
        flagged = np.concatenate([(b.under_covered | b.over_covered).numpy() for b in binned])
        toys = np.concatenate(
            [_toy_bin_average(design, toy_coverage[:, j], b.parameter) for b in binned]
        )
        out[f"BinnedWorstAbsDev{tag}"] = float(np.nanmax(np.abs(estimate - level)))
        out[f"BinnedFlaggedFrac{tag}"] = float(flagged.mean())
        out[f"BinnedMaxAbsDiffVsToys{tag}"] = float(np.nanmax(np.abs(estimate - toys)))

        smooth: SmoothCoverage = smooth_conditional_coverage(
            theta, indicator, nominal=level, evaluate_at=quadrature
        )
        out[f"SmoothFlaggedFrac{tag}"] = float(
            (smooth.under_covered | smooth.over_covered).double().mean()
        )
        out[f"SmoothMaxAbsDiffVsToys{tag}"] = float(
            np.abs(smooth.probability.numpy() - toy_coverage[design.truth_quadrature, j]).max()
        )
    return out


def exact_coverage(design: NeymanDesign, method: Any) -> np.ndarray | None:
    """Coverage ``[K, L]`` at every bank point from probability sums, without toys.

    ``None`` on a design that defines no outcome sum (the nuisance design).
    """
    total: np.ndarray | None = None
    for x, probability in design.outcome_chunks():
        member = method.sets(design.bank, x)  # [m, K, L]
        part = (probability[..., None] * member).sum(axis=0)
        total = part if total is None else total + part
    return total


def _evaluate(design: NeymanDesign, data: _Data, method: Any) -> tuple[dict[str, Any], str]:
    """Metrics of one method on one design, and the nuisance-coverage note."""
    coverage = np.stack(
        [
            method.covered_at(point, toys).mean(axis=0)
            for point, toys in zip(design.truth_theta, data.toys)
        ]
    )  # [G, L]
    exact = exact_coverage(design, method)
    t0 = perf_counter()
    masks = method.sets(design.bank, data.observations)
    eval_s = perf_counter() - t0
    lower, upper, empty = hull_intervals(masks, design.bank)
    width = np.where(empty, 0.0, upper - lower)

    metrics: dict[str, Any] = {}
    note = ""
    for j, (level, tag) in enumerate(zip(LEVELS, LEVEL_TAGS)):
        metrics[f"CoverageMean{tag}"] = float(coverage[:, j].mean())
        metrics[f"CoverageMin{tag}"] = float(coverage[:, j].min())
        metrics[f"CoverageMaxAbsDev{tag}"] = float(np.abs(coverage[:, j] - level).max())
        if exact is not None:
            metrics[f"ExactCoverageMin{tag}"] = float(exact[:, j].min())
            metrics[f"ExactCoverageMean{tag}"] = float(exact[:, j].mean())
            metrics[f"ExactUnderFrac{tag}"] = float(
                (exact[:, j] < level - UNDER_COVERAGE_MARGIN).mean()
            )
        if design.nuisance is not None:
            sigmas = np.unique(design.truth_theta[:, 1])
            pooled = np.array([coverage[design.truth_theta[:, 1] == s, j].mean() for s in sigmas])
            metrics[f"CoverageMaxAbsDevOverNuisance{tag}"] = float(np.abs(pooled - level).max())
            curve = ", ".join(f"{s:.2f}:{c:.4f}" for s, c in zip(sigmas, pooled))
            note += f"; coverage{tag} by sigma (pooled over mu) {curve}"
        maximum, mean = _endpoint_differences(
            lower[:, j], upper[:, j], data.exact_lower[:, j], data.exact_upper[:, j]
        )
        metrics[f"EndpointMaxAbsDiffVsExact{tag}"] = maximum
        metrics[f"EndpointMeanAbsDiffVsExact{tag}"] = mean
        if data.unadjusted_lower is not None and data.unadjusted_upper is not None:
            metrics[f"EndpointMaxAbsDiffVsUnadjusted{tag}"] = _endpoint_differences(
                lower[:, j], upper[:, j], data.unadjusted_lower[:, j], data.unadjusted_upper[:, j]
            )[0]
        metrics[f"MeanWidth{tag}"] = float(width[:, j].mean())
        metrics[f"EmptySetFrac{tag}"] = float(empty[:, j].mean())
    diagnostic = method.covered(data.diagnostic_theta[:, 0], data.diagnostic_x)
    metrics.update(_diagnostics(design, data, diagnostic, coverage))
    metrics["eval_s"] = eval_s
    return metrics, note


class NeymanSetsSuite(HarnessRunner):
    """Learned-critical-value Neyman sets vs exact constructions on known problems."""

    @property
    def name(self) -> str:
        return "neyman_sets"

    @property
    def description(self) -> str:
        return (
            "Neyman confidence sets with learned critical values (LF2I; quantile MLP, "
            "k-NN, re-scored k-NN) vs exact Feldman-Cousins / Student-t constructions, "
            "Wilks and central intervals (toy and exact coverage, endpoints, "
            "conditional-coverage diagnostics)"
        )

    @property
    def supported_datasets(self) -> list[str]:
        return list(DESIGNS)

    def methods(self) -> list[str]:
        return list(_METHODS)

    def design_methods(self, dataset_name: str) -> list[str]:
        """The methods that have a row on a design."""
        return DESIGNS[dataset_name].method_names()

    def library_name(self, method: str) -> str:
        return "torchregress" if method.startswith("tr_") else "reference"

    def library_version(self, method: str) -> str:
        if method.startswith("tr_"):
            import torchregress

            return str(torchregress.__version__)
        import scipy

        return f"scipy {scipy.__version__}"

    def method_notes(self, method: str) -> str:
        return {
            "tr_Neyman_LearnedCV": (
                "NeymanConfidenceSet(CriticalValueRegressor(method='mlp')) on simulated "
                "(theta, -2 log LR) pairs, theta uniform"
            ),
            "tr_Neyman_KNN": (
                "NeymanConfidenceSet.calibrate(method='knn'): finite-sample quantile of the "
                "k nearest calibration statistics lambda(mu_i; x_i)"
            ),
            "tr_Neyman_KNN_Rescored": (
                "NeymanConfidenceSet.calibrate(method='knn', statistic_fn=..., x=...): the "
                "neighbours' observations re-scored at the query, lambda(mu; x_i)"
            ),
            "tr_Neyman_KNN_Rescored_Conf95": (
                "re-scored k-NN with confidence=0.95: binomial upper confidence bound on "
                "the quantile instead of the finite-sample order statistic"
            ),
            "exact_FeldmanCousins": "likelihood-ratio ordered Neyman construction",
            "exact_reference": "Student-t interval (exact for the profile statistic)",
            "wilks_asymptotic": "chi2_1 quantile as critical value of the same statistic",
            "central_classical": "classical central interval truncated at the bound mu >= 0",
        }.get(method, "")

    # ------------------------------------------------------------------
    # One method on one design
    # ------------------------------------------------------------------

    def _fit(
        self, method: str, design: NeymanDesign, data: _Data, config: HarnessConfig
    ) -> tuple[Any, float, str]:
        """The method's membership object, its ``train_s`` and a note."""
        if method in _LIBRARY_METHODS:
            device = current_device()
            dtype = torch.float32 if device.type == "mps" else torch.float64
            alphas = [1.0 - level for level in LEVELS]
            parameters = data.calibration_theta[:, : design.n_parameters].to(device, dtype)
            statistic = data.calibration_statistic.to(device, dtype)
            note = f"; {design.budget.n_calibration} calibration pairs"
            t0 = perf_counter()
            if method == "tr_Neyman_LearnedCV":
                regressor = CriticalValueRegressor(
                    alphas,
                    method="mlp",
                    max_epochs=design.budget.max_epochs,
                    patience=design.budget.patience,
                    seed=int(config.seed),
                ).fit(parameters, statistic)
                confidence_set = NeymanConfidenceSet(regressor)
                note += f", best epoch {regressor.best_epoch_}, transform {regressor.transform_}"
            else:
                rescored, confidence = _KNN_ROWS[method]
                options: dict[str, Any] = {"method": "knn", "confidence": confidence}
                if rescored:
                    options["x"] = data.calibration_x.to(device, dtype)
                    options["statistic_fn"] = design.statistic_fn
                confidence_set = NeymanConfidenceSet.calibrate(
                    parameters, statistic, alphas, **options
                )
                fitted = confidence_set.critical_value_model
                assert isinstance(fitted, CriticalValueRegressor)
                note += f", k = {fitted.n_neighbors_} neighbours (library default)"
            train_s = perf_counter() - t0
            if design.nuisance is not None:
                note += (
                    "; regressor on (mu, sigma), C evaluated at the profiled sigma_hat_mu(x) "
                    f"clipped to {list(design.nuisance)}"
                )
            return _LearnedMethod(design, confidence_set), train_s, note
        if method == design.exact_method:
            note = ""
            if isinstance(design, PoissonBackground):
                note = (
                    "; upper limits made non-increasing in b as in the published tables "
                    "(max over b' in [b, b + 2]); train_s is the tabulation time"
                )
            return _ReferenceMethod(design, "exact"), design.exact_setup_s, note
        if method == "wilks_asymptotic":
            return _ReferenceMethod(design, "wilks"), 0.0, ""
        if method == "central_classical" and design.has_central:
            return _ReferenceMethod(design, "central"), 0.0, ""
        raise ValueError(f"method {method!r} is not defined on design {design.name!r}")

    def run(
        self,
        dataset_name: str = "",
        config: HarnessConfig | None = None,
        splits: dict[str, np.ndarray] | None = None,
        *,
        scenario_name: str | None = None,
    ) -> list[dict[str, Any]]:
        del splits, scenario_name
        cfg = config or HarnessConfig()
        budget = SMOKE_BUDGET if cfg.smoke else FULL_BUDGET
        known = dataset_name in DESIGNS
        methods = self.design_methods(dataset_name) if known else self.methods()
        bases = {
            method: {
                "Method": f"{self.name}/{method}",
                "Library": self.library_name(method),
                "LibraryVersion": self.library_version(method),
                "Dataset": dataset_name,
                "Suite": self.name,
                "SourceURL": "",
                "SyntheticFallback": False,  # synthetic by design: known truth
                "Device": str(current_device()),
            }
            for method in methods
        }
        if not known:
            return [
                {**base, "Notes": f"failed: unknown design {dataset_name!r}"}
                for base in bases.values()
            ]
        try:
            design = DESIGNS[dataset_name](budget)
            data = _prepare(design, int(cfg.seed))
        except Exception as exc:  # noqa: BLE001 - reported in every row of the design
            return [
                {**base, "Notes": f"failed: design setup: {type(exc).__name__}: {exc}"}
                for base in bases.values()
            ]
        standard_errors = ", ".join(
            f"{math.sqrt(level * (1.0 - level) / budget.n_toys):.4f} at {100 * level:g}%"
            for level in LEVELS
        )
        toys_note = (
            f"; coverage from {budget.n_toys} toys at each of {len(design.truth_theta)} true "
            f"parameter points (binomial SE {standard_errors}); "
            f"{len(data.observations)} observations for endpoints, bank step "
            f"{design.bank[1] - design.bank[0]:g}; diagnostics on {budget.n_diagnostic} "
            "held-out pairs"
        )
        if isinstance(design, PoissonBackground):
            toys_note += f"; exact coverage by pmf sums at the {design.bank.size} bank points"
        elif isinstance(design, BoundedGaussianMean):
            toys_note += (
                f"; exact coverage by quadrature (x cells of {budget.x_step:g}) at the "
                f"{design.bank.size} bank points"
            )
        rows: list[dict[str, Any]] = []
        for method, base in bases.items():
            try:
                fitted, train_s, note = self._fit(method, design, data, cfg)
                metrics, nuisance_note = _evaluate(design, data, fitted)
                rows.append(
                    {
                        **base,
                        **metrics,
                        "ToysPerPoint": budget.n_toys,
                        "GridPoints": len(design.truth_theta),
                        "train_s": train_s,
                        "Notes": self.method_notes(method) + note + toys_note + nuisance_note,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - one method failing must not drop the rest
                rows.append({**base, "Notes": f"failed: {type(exc).__name__}: {exc}"})
        return rows

    # HarnessRunner abstract surface (unused: custom run drives everything).
    def fit(self, method: str, splits: dict[str, np.ndarray], config: HarnessConfig) -> Any:
        raise NotImplementedError("neyman_sets uses custom run()")

    def predict(
        self, method: str, model_state: Any, X_test: np.ndarray, config: HarnessConfig
    ) -> dict[str, np.ndarray]:
        raise NotImplementedError("neyman_sets uses custom run()")

    def evaluate(
        self,
        method: str,
        predictions: dict[str, np.ndarray],
        y_test: np.ndarray,
        config: HarnessConfig,
    ) -> dict[str, float]:
        raise NotImplementedError("neyman_sets uses custom run()")


__all__ = ["NeymanSetsSuite"]

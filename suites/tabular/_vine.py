"""Vine-copula dependence for the ``joint_regression`` ladder (pyvinecopulib).

A two-step control from the statistics literature: per-target marginals joined by a
regular vine of parametric pair copulas, fitted on the same out-of-fold normal scores
as the library's rungs.  The vine is unconditional (the same copula for every ``x``),
so it sits between the constant Gaussian copula and the covariate-dependent rungs.

On the normal-score scale ``z`` the density is

.. math::
    \\log q(z) = \\log c\\big(\\Phi(z_1), \\dots, \\Phi(z_d)\\big) + \\sum_j \\log \\varphi(z_j),

with ``c`` the vine copula density; draws are ``\\Phi^{-1}`` of the vine's uniform draws.
``pyvinecopulib`` is imported when the rung is fitted, so the suite runs without it
(the row then reads ``failed: ModuleNotFoundError``).
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional

import numpy as np
import torch
from scipy import stats
from torch import Tensor
from torchregress.joint import JointPredictive
from torchregress.joint.dependence import Dependence

#: Parametric pair-copula families (with rotations, chosen by AIC per pair).  The
#: nonparametric ``tll`` family is left out: it is slow to evaluate on the many
#: draws the suite scores.
FAMILIES = ("indep", "gaussian", "student", "clayton", "gumbel", "frank", "joe")
_EPS = 1e-6


def _uniform(z: np.ndarray) -> np.ndarray:
    return np.clip(stats.norm.cdf(z), _EPS, 1.0 - _EPS)


class VineDependence(Dependence):
    """A regular vine copula on normal scores (pyvinecopulib, parametric families, AIC)."""

    name = "vine_copula"

    def __init__(self, seed: int = 0, num_threads: Optional[int] = None) -> None:
        super().__init__()
        self.seed = int(seed)
        self.num_threads = int(num_threads or max(1, min(8, os.cpu_count() or 1)))
        self.vine_: Any = None

    def fit(self, z: Tensor, x: Optional[Tensor] = None) -> "VineDependence":
        import pyvinecopulib as pv

        start = time.perf_counter()
        self._remember(z, None)
        u = _uniform(z.detach().cpu().double().numpy())
        controls = pv.FitControlsVinecop(
            family_set=[getattr(pv.BicopFamily, f) for f in FAMILIES],
            selection_criterion="aic",
            num_threads=self.num_threads,
        )
        if hasattr(pv.Vinecop, "from_data"):  # pyvinecopulib >= 0.7
            self.vine_ = pv.Vinecop.from_data(u, controls=controls)
        else:
            self.vine_ = pv.Vinecop(u, controls=controls)
        self.fit_time_ = time.perf_counter() - start
        return self

    def predictive(self, n: int, x: Optional[Tensor] = None) -> "VineScores":
        if self.vine_ is None:
            raise RuntimeError("VineDependence is not fitted")
        return VineScores(self, int(n))


class VineScores(JointPredictive):
    """The fitted vine's score density for ``n`` rows (the same for every row)."""

    has_density = True

    def __init__(self, dependence: VineDependence, n: int) -> None:
        self.dependence = dependence
        self._n = n

    @property
    def batch_size(self) -> int:
        return self._n

    @property
    def event_dim(self) -> int:
        return self.dependence.event_dim

    @property
    def dtype(self) -> torch.dtype:
        return self.dependence._dtype

    @property
    def device(self) -> torch.device:
        return self.dependence._device

    def log_prob(self, y: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        if mask is not None:
            raise NotImplementedError("the vine rung does not integrate out missing targets")
        z = y.detach().cpu().double()
        flat = z.reshape(-1, z.shape[-1]).numpy()
        density = np.asarray(
            self.dependence.vine_.pdf(_uniform(flat), num_threads=self.dependence.num_threads)
        )
        log_q = np.log(np.maximum(density, 1e-300)) + stats.norm.logpdf(flat).sum(-1)
        return torch.from_numpy(log_q).reshape(z.shape[:-1]).to(device=y.device, dtype=y.dtype)

    def sample(self, n_samples: int) -> Tensor:
        # Seeds from the torch RNG: reproducible under the suite's seeding, new draws per call.
        seeds = [self.dependence.seed, int(torch.randint(0, 2**31 - 1, (1,)))]
        u = np.asarray(
            self.dependence.vine_.simulate(
                self._n * n_samples, seeds=seeds, num_threads=self.dependence.num_threads
            )
        )
        z = stats.norm.ppf(np.clip(u, _EPS, 1.0 - _EPS)).reshape(self._n, n_samples, -1)
        return torch.from_numpy(z).to(device=self.device, dtype=self.dtype)

"""The vine-copula comparator rung of ``joint_regression`` (pyvinecopulib)."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("pyvinecopulib")

from suites.tabular._vine import VineDependence  # noqa: E402
from torchregress.joint import GaussianCopula, IndependenceDependence  # noqa: E402


def _scores(n: int, seed: int) -> torch.Tensor:
    corr = torch.tensor([[1.0, 0.6, 0.3], [0.6, 1.0, 0.5], [0.3, 0.5, 1.0]], dtype=torch.float64)
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, generator=gen, dtype=torch.float64) @ torch.linalg.cholesky(corr).T


def test_vine_matches_the_gaussian_copula_on_gaussian_scores() -> None:
    z_train, z_test = _scores(3000, 0), _scores(3000, 1)
    vine = VineDependence(seed=0, num_threads=1).fit(z_train)
    gauss = GaussianCopula().fit(z_train)
    indep = IndependenceDependence().fit(z_train)
    lv, lg, li = (float(m.log_prob(z_test).mean()) for m in (vine, gauss, indep))
    assert abs(lv - lg) < 0.03, (lv, lg)
    assert lv > li + 0.2, (lv, li)


def test_vine_draws_and_density_shapes() -> None:
    vine = VineDependence(seed=0, num_threads=1).fit(_scores(2000, 2))
    pred = vine.predictive(5)
    torch.manual_seed(0)
    draws = pred.sample(400)
    assert draws.shape == (5, 400, 3) and draws.dtype == torch.float64
    assert pred.log_prob(draws).shape == (5, 400)
    flat = draws.reshape(-1, 3)
    corr = torch.corrcoef(flat.T)
    assert abs(float(corr[0, 1]) - 0.6) < 0.08
    with pytest.raises(NotImplementedError):
        pred.log_prob(draws[:, 0], mask=torch.ones(5, 3, dtype=torch.bool))

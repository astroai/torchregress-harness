"""Conditional density heads on a shared MLP trunk.

Every head sees the same trunk (``in -> 128 -> 128``, SiLU) and differs only in
the output distribution:

* ``gauss_diag_K{1,3}``: ``MixtureDensityLoss(covariance_type="diagonal")`` (Gaussian);
* ``gauss_full_K{1,3}``: ``MixtureDensityLoss(covariance_type="full")`` (precision
  Cholesky, Gaussian);
* ``t5_full_K{1,3}``: the same with Student-t components, ``df = 5`` fixed;
* ``tlearn_full_K{1,3}``: Student-t components, one shared learnable ``df`` (init 5);
* ``nsf``: zuko neural spline flow (3 transforms, ``[64, 64]``, 16 bins,
  ``recommended_tail_bound``) conditioned on the trunk output, as in
  ``suites/_flow_recipe.py``.

Mixture heads use the exact ``StudentTMixture`` marginal CDF and quantiles; the
flow uses 1000 samples per row for both.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torchregress.losses import MixtureDensityLoss, StudentTMixture

HIDDEN = 128
NSF_SAMPLES = 300


@dataclass(frozen=True)
class HeadSpec:
    name: str
    kind: str  # "mdn" | "nsf"
    n_components: int = 1
    covariance_type: str = "full"
    df: float = math.inf
    learn_df: bool = False

    @property
    def family(self) -> str:
        if self.kind == "nsf":
            return "flow"
        if math.isinf(self.df) and not self.learn_df:
            return "gauss_diag" if self.covariance_type == "diagonal" else "gauss_full"
        return "t_learn" if self.learn_df else "t_fixed"


HEADS: dict[str, HeadSpec] = {
    h.name: h
    for h in (
        HeadSpec("gauss_diag_K1", "mdn", 1, "diagonal"),
        HeadSpec("gauss_diag_K3", "mdn", 3, "diagonal"),
        HeadSpec("gauss_full_K1", "mdn", 1, "full"),
        HeadSpec("gauss_full_K3", "mdn", 3, "full"),
        HeadSpec("t5_full_K1", "mdn", 1, "full", 5.0),
        HeadSpec("t5_full_K3", "mdn", 3, "full", 5.0),
        HeadSpec("tlearn_full_K1", "mdn", 1, "full", 5.0, True),
        HeadSpec("tlearn_full_K3", "mdn", 3, "full", 5.0, True),
        HeadSpec("nsf", "nsf"),
    )
}


class DensityModel(nn.Module):
    """Trunk + density head in standardised target units."""

    def __init__(self, spec: HeadSpec, in_dim: int, n_targets: int, y_train_std: Tensor) -> None:
        super().__init__()
        self.spec = spec
        self.n_targets = n_targets
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, HIDDEN), nn.SiLU()
        )
        self.tail_bound: float | None = None
        if spec.kind == "mdn":
            self.mdn = MixtureDensityLoss(
                n_components=spec.n_components,
                n_features=n_targets,
                covariance_type=spec.covariance_type,
                df=spec.df,
                learn_df=spec.learn_df,
            )
            self.out = nn.Linear(HIDDEN, self.mdn.expected_output_size)
        elif spec.kind == "nsf":
            from torchregress.losses.nflows import (
                NormalizingFlowLoss,
                create_flow_model,
                recommended_tail_bound,
            )

            self.tail_bound = float(recommended_tail_bound(y_train_std))
            flow = create_flow_model(
                n_features=n_targets,
                context_dim=HIDDEN,
                flow_type="nsf",
                n_transforms=3,
                hidden_features=[64, 64],
                bins=16,
                bound=self.tail_bound,
            )
            self.flow = NormalizingFlowLoss(flow=flow)
        else:
            raise ValueError(spec.kind)

    # -- parameter groups -------------------------------------------------

    def df_parameters(self) -> list[nn.Parameter]:
        if self.spec.kind == "mdn" and self.spec.learn_df:
            return [self.mdn.raw_df]
        return []

    def df_value(self) -> float | None:
        if self.spec.kind != "mdn" or (math.isinf(self.spec.df) and not self.spec.learn_df):
            return None
        return float(torch.as_tensor(self.mdn.df).detach())

    # -- densities --------------------------------------------------------

    def mixture(self, x: Tensor) -> StudentTMixture:
        return self.mdn.distribution(self.out(self.trunk(x)))

    def log_prob(self, x: Tensor, y: Tensor) -> Tensor:
        if self.spec.kind == "mdn":
            return self.mixture(x).log_prob(y)
        return self.flow.log_prob(self.trunk(x), y)

    def sample(self, x: Tensor, n: int) -> Tensor:
        """``[n, B, P]`` draws."""
        if self.spec.kind == "mdn":
            return self.mixture(x).sample((n,))
        return self.flow.sample(self.trunk(x), n_samples=n).reshape(len(x), n, -1).transpose(0, 1)

    def draws_median_pit(
        self, x: Tensor, y: Tensor, n_draws: int, at: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """Draws ``[S, B, P]``, marginal medians ``[B, P]``, PIT values ``F_p(y_p) [B, P]``
        and, if ``at [B, P]`` is given, the marginal CDF ``F_p(at_p) [B, P]``.

        Mixture heads: ``n_draws`` draws, exact median and CDFs. Flow: ``max(n_draws,
        NSF_SAMPLES)`` draws reused for everything (sampling the autoregressive flow
        is the bottleneck of the whole benchmark).
        """
        if self.spec.kind == "mdn":
            mix = self.mixture(x)
            cdf_at = mix.marginal_cdf(at) if at is not None else None
            return mix.sample((n_draws,)), mix.marginal_quantile(0.5), mix.marginal_cdf(y), cdf_at
        draws = self.sample(x, max(n_draws, NSF_SAMPLES))
        pit = (draws <= y.unsqueeze(0)).to(y.dtype).mean(0)
        cdf_at = (draws <= at.unsqueeze(0)).to(y.dtype).mean(0) if at is not None else None
        return draws, draws.median(0).values, pit, cdf_at

    @property
    def quantile_method(self) -> str:
        return "exact (StudentTMixture)" if self.spec.kind == "mdn" else f"{NSF_SAMPLES} samples"

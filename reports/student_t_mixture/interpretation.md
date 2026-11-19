## Summary (hand-written; numbers from the artifacts below)

**Correctness: no defects found.** All 391 parity cases pass. Against scipy, `log_prob`, masked marginals, linear observations, censored limits, conditioning, marginal CDFs and moments agree to 1e-13 to 1e-15 relative. The `MixtureDensityLoss` output layout matches an independent NumPy decode, and `df = inf` matches `torch.distributions.MixtureSameFamily` to 1e-15. At large df torchregress is *more* accurate than scipy: its max error against 50-digit mpmath is about 1e-11 for df up to 1e12, while scipy's `multivariate_t` error is 6e-10 at df = 1e6 and 1e-3 at df = 1e12. The one precision limit is in upper-tail quantiles at q = 1 - 1e-6 with df <= 1: the forward error reaches 4e-10 relative, which is inherent to solving F(x) = q in CDF space (the backward error is at most 1.5 ulp).

**Speed: Student-t costs nothing over Gaussian.** On CPU, float32, the same code path runs `log_prob` fwd+bwd at 1.00x the Gaussian time. With df = inf it runs at 0.93x the speed of `MixtureSameFamily(MultivariateNormal)`. The precision-Cholesky form that MDN heads use is about 2x faster than either. Against a per-component Python loop:
- the batched observation likelihood is 1.5x faster on the geomean, and 1.7-3.6x faster when D > P = 5;
- exact quantiles are 6-14x faster than 60-step bisection.

`condition` is the exception: at P = 5 it is 1.1-3.3x *slower* than a naive dense loop (`Sigma - c c^T / s`, then a Cholesky), and it is on par at P = 16 (0.8-1.3x). That is the price of the cancellation-free rank-one downdate. Quantiles for B = 1e5, K = 8, P = 16 take 49 s. GPU timings were not run (no CUDA on this host; the `gpu` env command is in "Reproduce").

**Does a Student-t mixture beat Gaussian mixtures?** It depends on whether the data have heavy tails. The tables below use paired 95 % t-tests over 5 seeds.

- **Heavy-tailed truth or real data with outliers: Student-t wins clearly.**
  - `heavy_t` (truth: t with df = 3): the learnable-df head recovers df = 3.2 ± 0.1. Its excess NLL over the oracle is 0.025 nats, against 0.090 for the best Gaussian mixture (`gauss_full_K3`) and 0.086 for the NSF. Calibration is fine (cov95 0.947).
  - `mt_scm20d` (16 real targets): every Student-t head beats every Gaussian head by at least 2.3 nats per row (NLL -1.5 to -1.6 vs +0.8 for the best Gaussian; learned df 3.5-4.4).
  - With a single component (K = 1), the t beats the Gaussian on 5 of 8 tasks, including skewed and bimodal ones.
- **Gaussian or Gaussian-mixture truth: Gaussian wins, and fixed df = 5 is the wrong default.**
  - On `heteroscedastic`, `correlated`, `bimodal` and `rare_tail`, `t5_full_K3` loses 0.04-0.13 nats to `gauss_full_K3`.
  - It also over-covers: cov95 0.96-0.98, and the fraction of rows outside the 99 % interval is 0.03-0.45 of nominal.
  - The learnable df fixes most of this. On the five synthetic tasks without heavy tails, `tlearn_full_K3` is within seed noise of `gauss_full_K3` on three (`skewed`, `heteroscedastic`, `correlated`) and loses 0.013 nats on `bimodal` and `rare_tail`. Its df does not run to infinity, though (it stops at 10-17), so its extreme intervals stay slightly too wide (tail ratio 0.4-0.8).
- **CRPS and point metrics barely separate the mixture heads** on synthetic data (at K = 3, differences <= 0.6 %). On `mt_scm20d`, *all* full-covariance mixture heads (Gaussian and t) have much worse marginal CRPS and MAE than the diagonal Gaussian K = 1 and the NSF: CRPS 0.27-0.31 vs 0.18. The large NLL gain of the t heads there comes from joint structure and tails, not from sharper per-label predictions. Check per-label point accuracy before switching a production head.

**Rare metal-poor tail (1.5 % population, noisier labels).** Here the number of components matters, not the tail family.
- Rare membership is only partly predictable from x, so even the true density gives cov95 = 0.36 and a median bias of +1.48 dex on rare stars. That oracle row is the attainable target.
- With K = 3:
  - Gaussian full is at the oracle: tail mass 1.02x the oracle's expected number of [Fe/H] < -1.2 stars, rare-member AUC 0.820 vs the oracle's 0.822, cov95 0.39.
  - Learned-df t is within seed noise on rare NLL, coverage gap, bias and tail mass, but slightly worse at ranking (AUC 0.812, significant).
  - Fixed df = 5 is worse at ranking (AUC 0.789).
  - The NSF is within noise of learned-df t on rare NLL, coverage and tail mass, but ranks the members worse (AUC 0.794).
- With K = 1 every head fails. The Student-t K = 1 has a much better rare-row NLL than the Gaussian K = 1 (7.4 vs 11.0) but is the *worst* for candidate selection: tail mass 0.28-0.45x and AUC 0.62-0.66. Symmetric heavy tails spread probability on both sides instead of modelling a one-sided rare population.

**Against the NSF.** The best Student-t mixture beats the NSF on 5 of 8 tasks in NLL (`heavy_t`, `bimodal`, `heteroscedastic`, `correlated`, `rare_tail`). The NSF wins on `skewed` and clearly on `mt_scm20d` (NLL -2.49 vs -1.62, and the best CRPS). `mt_jura` (72 test rows) separates nothing. The NSF costs 3.4x per epoch, and its autoregressive sampling dominates evaluation: about 0.17 s per row for 300 draws in 16 dimensions on one thread.

**Recommendation for the downstream head.**
- Use a full-covariance mixture with K >= 3 and a **learnable** df (`MixtureDensityLoss(df=5.0, learn_df=True)`, with a larger learning rate on `raw_df`). Across these tasks it is never worse than 0.035 nats behind the best Gaussian mixture, and it is far ahead when the labels have heavy tails or outliers.
- Do not use a fixed df = 5.
- Do not rely on heavy tails, rather than mixture components, to capture a rare sub-population.
- If per-label point accuracy matters as much as joint NLL, keep a diagonal or flow baseline in the comparison (see `mt_scm20d`).

**Caveats.**
- The synthetic tasks favour different families by construction (`heavy_t` the t; `bimodal`, `heteroscedastic`, `correlated` and `rare_tail` Gaussians or Gaussian mixtures). That is the point of the grid, so read the verdict per task, not as a count.
- One trunk and one optimiser setting for every head; no per-head tuning. The learnable df gets lr 1e-2 (at Adam's default 1e-3 it barely moves from its initial value in this training budget).
- `best_t` / `best_gauss` are chosen by mean test NLL before the paired test, which slightly favours them (winner's curse).
- NSF coverage and PIT use 300 draws per row, and NSF metrics on `mt_scm20d` use 1000 of its 1794 test rows.
- `mt_jura` is too small to separate anything.
- Each job runs single-threaded on 4 workers. Two independent runs gave bit-identical NLLs for all 360 jobs.

**torchregress follow-ups (no correctness bugs found).**
1. `StudentTMixture.condition` is 1.7-3.3x slower than a dense loop at P = 5 on CPU. A size-based fallback, or fusing the closed-form `G` construction, would help small P.
2. `marginal_quantile` could solve upper levels on the survival function to remove the ~eps/(1 - q) forward-error floor.
3. `MixtureDensityLoss.forward(mask=...)` still drops every row with a missing label (`mask.all(-1)`), although `StudentTMixture.log_prob(mask=...)` now gives the exact marginal.
4. `MixtureDensityLoss.predict_interval` still uses 10,000 Monte Carlo draws although exact `marginal_quantile` is available.
5. The learnable `raw_df` is created in float32, so a float64 module starts at df = 5 + O(1e-7).

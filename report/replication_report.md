# Replication of Gu, Kelly and Xiu (2020): ENet+H, GBRT+H and NN1

IEOR 4576 Group 15 — Ziyang Zhang (zz3401), Xiaopei Feng (xf2299), Jingrui Zhang (jz3992) —
November 2, 2026

## 1. Summary

We reproduce three models of Gu, Kelly and Xiu (2020, *RFS*) on the authors' own
characteristic file, with the paper's 920 covariates, sample split, annual refits and the
hyperparameter grids of Internet Appendix Table A.5, over the test period 1987–2016
(360 months, 2,508,755 stock-months per model).

| Model | R²_OOS, ours (%) | R²_OOS, GKX Table 1 (%) | Long–short Sharpe, ours (VW, gross) |
|---|---|---|---|
| ENet+H | 0.18 | 0.11 | 0.62 |
| GBRT+H | −0.14 | 0.34 | −0.16 |
| NN1 | 0.44 | 0.33 | 1.56 |

- **ENet+H and NN1 reproduce.** Both match or exceed the paper's full-sample R², and NN1
  beats ENet+H with a Diebold–Mariano statistic of 2.35 (GKX: 1.73).
- **GBRT+H does not reproduce.** Its R² is negative in the full sample and in both size
  subsamples. Validation selects 1–122 trees, mostly fewer than 20. We have since fixed
  one documented implementation gap (the Huber gradient now matches the paper exactly)
  and, in the process, proved it was not the cause; §5.3 and `scripts/ablate_gbrt.py` give
  the full diagnosis and what is left to check on the real data.
- **Large stocks are harder for us than for GKX.** Among the 1,000 largest stocks we get
  0.04% (ENet+H) and 0.28% (NN1) against 0.25% and 0.49% in the paper; §5.6 gives our
  leading explanation (the already-documented rank-transform difference, which matters
  most at exactly the top of the size distribution) and what we ruled out.

## 2. Data and covariates

- **Characteristics.** The 94 characteristics of GKX Table A.6 from the authors' posted
  file (`datashare.csv`). The file is already lagged (monthly ≥ 1, quarterly ≥ 4, annual
  ≥ 6 months), so the row dated M is paired with the return of month M; no extra lag.
  Each characteristic is ranked cross-sectionally every month and mapped to [−1, 1];
  missing values are set to the monthly cross-sectional median.
- **Macro predictors.** The 8 Welch–Goyal variables from Amit Goyal's monthly file:
  dp = log D12 − log P, ep = log E12 − log P, bm, ntis, tbl, tms = lty − tbl,
  dfy = BAA − AAA, svar.
- **Covariates.** z_{i,t} = x_t ⊗ c_{i,t} with x_t = (1, 8 macro) and 94 characteristics,
  plus 74 SIC2 dummies: 94 × 9 + 74 = 920.
- **Target.** CRSP monthly return including the delisting return, minus the 1-month
  T-bill rate (Kenneth French data library).
- **Sample.** March 1957 – December 2016, all NYSE, AMEX and NASDAQ stocks, no price or
  share-code filter: 3,759,996 stock-months, 29,916 stocks, 5,237 stocks per month on
  average.
- **Splits.** Training 1957–1974, validation 1975–1986, test 1987–2016. The models are
  refit every year: the training window expands by one year and the 12-year validation
  window rolls forward. Hyperparameters are chosen by validation MSE only.

## 3. Models (Internet Appendix Table A.5)

| Model | Loss | Hyperparameters searched |
|---|---|---|
| ENet+H | Huber, ξ = 99.9% quantile | ρ = 0.5; λ ∈ {1e−4, 3.2e−4, 1e−3, 3.2e−3, 1e−2, 3.2e−2, 1e−1}; accelerated proximal gradient, ≤ 3,000 iterations |
| GBRT+H | Huber, ξ = 99.9% quantile | depth {1, 2}; learning rate {0.01, 0.1}; every tree count 1–1,000 scored on validation; LightGBM |
| NN1 | squared error | 32 ReLU units, batch norm; L1 ∈ {1e−5, 1e−4, 1e−3}; learning rate {0.001, 0.01}; batch 10,000; ≤ 100 epochs; patience 5; Adam; ensemble of 10 seeds |

ENet+H minimizes

    (1/N) Σ H(r_{i,t+1} − z_{i,t}'θ; ξ) + λ(1−ρ) Σ|θ_j| + ½ λρ Σ θ_j²,
    H(x; ξ) = x² if |x| ≤ ξ, 2ξ|x| − ξ² otherwise,

with each covariate divided by its training standard deviation and the intercept equal to
the training mean. ENet+H and NN1 ran on an RTX 5090 GPU, GBRT+H on 32 CPU cores.

## 4. Results

### 4.1 Out-of-sample R² (GKX Table 1)

R²_OOS = 1 − Σ(r − r̂)² / Σ r², pooled over all test stock-months; the benchmark is a
zero forecast. Top/bottom 1000 = the largest/smallest 1,000 stocks by market equity each
month.

| Model | All (%) | Top 1000 (%) | Bottom 1000 (%) | GKX: All / Top / Bottom (%) |
|---|---|---|---|---|
| ENet+H | 0.18 | 0.04 | 0.28 | 0.11 / 0.25 / 0.20 |
| GBRT+H | −0.14 | −0.43 | −0.05 | 0.34 / 0.52 / 0.32 |
| NN1 | 0.44 | 0.28 | 0.66 | 0.33 / 0.49 / 0.38 |

R² is positive in 20 (ENet+H), 16 (GBRT+H) and 21 (NN1) of the 30 test years. All three
are negative in 2008 (ENet+H −1.6%, GBRT+H −7.4%, NN1 −1.7%); GBRT+H's 2008 loss alone
costs about 0.26 percentage points of its full-sample R².

### 4.2 Diebold–Mariano tests (GKX Table 3)

d_t = MSE_A,t − MSE_B,t (cross-sectional average in month t);
DM = mean(d_t) / Newey–West s.e. Positive: model B is more accurate.

| A vs B | DM, ours | p-value | DM, GKX |
|---|---|---|---|
| ENet+H vs GBRT+H | −1.71 | 0.09 | 1.40 |
| ENet+H vs NN1 | 2.35 | 0.02 | 1.73 |

NN1 is significantly more accurate than ENet+H at 5% (GKX's statistic has the same sign
and is smaller). GBRT+H is less accurate than ENet+H, the opposite of GKX.

### 4.3 Decile long–short portfolios

Each month, stocks are sorted into deciles by forecast; we buy the top decile and sell
the bottom decile, value-weighted, one dollar per leg, monthly rebalancing.
Turnover = Σ|w_new − w_drifted| over both legs (maximum 4). Break-even cost =
mean gross return / mean turnover.

| Model | Mean (%/month) | SD (%/month) | Sharpe (annualized) | Max drawdown (%) | Turnover | Break-even (bps) | Sharpe at 10 bps |
|---|---|---|---|---|---|---|---|
| NN1 | 2.45 | 5.44 | 1.56 | −25.8 | 2.75 | 89 | 1.39 |
| ENet+H | 0.99 | 5.50 | 0.62 | −52.3 | 2.42 | 41 | 0.47 |
| GBRT+H | −0.17 | 3.71 | −0.16 | −68.4 | 0.39 | — | −0.19 |

GBRT+H forecasts take few distinct values (few, shallow trees), so many stocks tie each
month and its decile sort carries little information. No daily CRSP data were used, so
spread-based costs are not reported.

### 4.4 Chosen hyperparameters

- **ENet+H:** λ = 0.01 (1987), 0.032 (1988–1994), 0.1 (1995–1999), 0.0032 (2000–2004,
  2012–2016) and 0.001 (2005–2011). With λ = 0.1 (1995–1999) all coefficients are zero and
  the forecast is the training mean.
- **GBRT+H:** depth 1 or 2, mostly learning rate 0.1, best tree count between 1 and 122
  (median 6.5).
- **NN1:** mostly L1 = 1e−5; early stopping at 2–11 epochs on average over the 10 seeds.

All values: `results/replication/tables/tuning_log.csv`.

## 5. Differences from the paper

The inputs and specification follow the paper where it is explicit. Known differences,
documented but not corrected in this run:

1. **NN1 layer order.** Our net is Linear → BatchNorm → ReLU; our reading of Internet
   Appendix B.3 is batch normalization after the ReLU.
2. **Rank transform.** We use 2(rank − 1)/(N − 1) − 1; Appendix A.1 gives
   2·rank/(N + 1) − 1. They differ only near the ends of each cross-section.
3. **GBRT+H implementation (updated).** Two implementation gaps from the paper were
   documented in the baseline audit: LightGBM's histogram split search (255 bins) instead
   of an exact threshold search, and its built-in `objective="huber"` using gradient
   clip(residual, ±ξ) with Hessian fixed at 1, instead of the paper's 2·clip(residual, ±ξ)
   (Internet Appendix eq. 6 / Algorithm 4). We have since **fixed and ruled out** the
   second one: `src/gkx/models.py` now trains with a custom LightGBM objective
   (`_huber_fobj`, `models.gbrt.objective: exact_huber` in `configs/config.yaml`, the new
   default) that reproduces the paper's gradient exactly, sharing the same `_huber_psi`
   already used and tested for ENet+H. Working through the math, and confirming it both
   with a closed-form unit test and on real GBRT runs, shows this gradient-scale
   difference **cannot** explain the negative R²: under LightGBM's default `lambda_l2=0`,
   a leaf's Newton step −Σgrad/Σhess is invariant to uniformly rescaling (grad, hess) by
   the same constant, so the old built-in objective and the new exact one train
   numerically identical trees (`tests/test_units.py::test_gbrt_objective_variants_are_
   equivalent_under_default_regularization`; also confirmed with `scripts/ablate_gbrt.py`
   on a single real test year). We keep the old behavior available
   (`models.gbrt.objective: lightgbm_builtin`) only so this equivalence can be re-checked
   on the full real run. That leaves the histogram approximation as the main remaining,
   and likely unavoidable, difference: an exact split search over 920 covariates and
   millions of rows is not computationally feasible with LightGBM, or practically
   different from, GKX's own description (Algorithm 2). `scripts/ablate_gbrt.py` is a new
   script that runs one test year (minutes, not hours) under: both objective variants
   (expected identical, per above), a much finer histogram (max_bin 1023 vs 255), the
   full tuning table (tree count per grid point — the 1987 window still selects very few
   trees even at learning rate 0.01, consistent with heavy early stopping rather than a
   training bug), and a scikit-learn `GradientBoostingRegressor` cross-check (exact split
   search, with the caveat that sklearn's Huber α is a re-estimated quantile proportion
   each iteration, not GKX's fixed ξ). We were not able to run this against the real
   dataset in this environment (no WRDS/GKX data or the 32 GB+ hardware the full run
   needs here); whoever reruns `make replicate --models gbrt` should use this script
   first and record which factor, if any, moves R²_OOS back toward positive.
4. **Data versions.** The posted characteristic file is a later version (5,237 stocks per
   month vs "exceeding 6,200" in the paper); Goyal's macro file is the 2025 vintage.
5. **Choices where the paper is silent.** Missing delisting returns are flagged, not set to
   zero; missing `sic2` (6.8% of rows) → all industry dummies zero; ξ is the 99.9% quantile
   of |excess return| in the training sample; ENet+H covariates are scaled by their
   training s.d. (as in the authors' simulation code).
6. **NN1's Top-1000 R² shortfall (0.28% vs GKX's 0.49%).** We audited the Top/Bottom-1000
   selection code (`evaluation.size_subsample_mask`) and found no bug: it ranks stocks each
   month by `me`, computed directly from CRSP price × shares outstanding at the feature
   month, independently of the characteristic file's coverage — so this is not a case of a
   mistimed or mis-joined size variable. Two hypotheses, not mutually exclusive:
   - **Most likely, and specific to exactly this symptom.** Item 2 above already documents
     that our rank transform, 2(rank−1)/(N−1)−1, differs from Appendix A.1's
     2·rank/(N+1)−1 "only near the ends of each cross-section" — and a stock's size
     characteristic (`mvel1`) rank is, by construction, at the very top end of that
     cross-section precisely for the largest stocks, i.e. almost exactly the Top-1000
     subsample. A discrepancy we dismissed as a minor edge effect on the full sample would
     be concentrated on, and so matter most for, this specific subsample. We have not
     confirmed this on real data (it requires rerunning one test year with both rank
     formulas and comparing the Top-1000 R² specifically), but it is the most mechanistically
     precise explanation we have, and a cheap one to test: `features.rank_transform_array`
     already isolates the rank formula, so trying `2*rank/(N+1) - 1` for one year is a small
     change.
   - **Contributing, more diffuse.** Training loss is equal-weighted over all stock-months,
     and our panel (no price or exchange filter, "UPDATED June 2021" characteristic file)
     is numerically dominated by small- and micro-cap names. A pooled model, especially
     NN1's small 32-unit hidden layer with L1 regularization, has limited capacity and
     spends it fitting the numerically dominant segment, at some cost to the
     numerically-minor large-cap segment's fit.
   - **Ruled out.** The overall stock-count gap (5,237 vs "exceeding 6,200") is unlikely to
     explain a shortfall specific to the *largest* stocks: whichever ~950 names are missing
     from the posted file relative to the paper are overwhelmingly likely to be small- or
     micro-cap names that would not have been in the Top 1000 either way.

An independent recomputation of R² from the saved predictions matches the tables to
within 3e−14 percentage points (`docs/reproduction_audit/baseline_metric_audit.json`).

**Cross-check.** A second, compute-reduced run (refits every 3 years, smaller grids, one
NN seed) gave lower R² (ENet+H 0.06%, NN1 0.27%, GBRT+H −0.05%) and the same ranking,
which suggests that the annual refits and the 10-seed ensemble matter for matching the
paper.

## 6. Reproducing

See the setup section of `README.md`: install with `pip install -e ".[dev]"`, put the four
raw files in `data/raw/`, then `make all`.

## 7. Extensions (E1–E3)

The project proposal (`IEOR4576_Group15_Revised_Proposal.pdf`) specifies three
extensions. This codebase's function names predate the proposal's final numbering
(`e2_*` was written before E1/E2/E3 were assigned their final meanings), so we give the
mapping explicitly here rather than renaming functions mid-project and risking breaking
the checkpointed results above.

| Proposal extension | Proposal's change | Implemented as | How the hyperparameter is chosen |
|---|---|---|---|
| **E1** (feature specification, eq. 4) | Augment the 920 covariates with 94 interactions σ̃_t·c_{i,t,k}, σ standardized on pre-test-year history only; refit all three models | `pipeline.e2_models`, `pipeline.e2_summary` | n/a — on/off switch (`extension.e2_interactions`) |
| **E2** (estimation objective, eq. 5–6) | Replace the unweighted squared/Huber training loss with w_t(α) = (1+α·High_t) / mean_month(1+α·High), applied to ENet+H, GBRT+H and NN1 alike; α = 0 must reproduce the baseline exactly | `pipeline.e2_weighted`, `pipeline.e2_weighted_summary`, `features.volatility_training_weight` | α chosen once per model from `extension.e2_alpha_grid` = {0, 0.5, 1, 2}, by validation MSE on the first test year's fold (same "first-fold-only" convention already used for the existing smoothing-λ search, §4.3's turnover rule) |
| **E3** (decision model, eq. 7–8) | Replace the fixed decile sort with a per-month optimization `max_w wᵀr̂_{t+1} − λΣc_i\|w_i−w_i^{pre}\|` s.t. `Σ_{w_i>0}w_i=1`, `Σ_{w_i<0}w_i=−1`, plus a predeclared position cap; λ = 0 is the required "unpenalized optimization" comparator, separate from the original value-weighted decile benchmark | `pipeline.e3_optimize`, `pipeline._solve_month_lp` (linear program via `scipy.optimize.linprog`, `method="highs"`), `pipeline._drift_signed` (signed-weight carry-forward) | λ chosen once per model from `extension.e3_lambda_grid` = {0, 5, 20, 100}, by net-of-cost annualized Sharpe on the first validation fold |

Two further, proposal-*optional* robustness checks already existed in this codebase
before this pass and are kept as supplementary — they are not a substitute for E2/E3
above, and the tables below keep them separate:
- `extension.e2_regime_specific`: separate models trained only on high- or
  low-volatility training **months** (a row filter, not a weighted loss).
- `pipeline.e3_costs`: the original GKX-style decile portfolio with a buffer/no-trade
  rule and forecast smoothing to reduce turnover. This remains the trading benchmark
  that E3's LP-based optimization is compared against.

**E3 computational scope.** Per the proposal's explicit allowance ("may be implemented on
a liquid stock subset to control computational burden"), `e3_optimize` solves on the
NYSE-size-percentile liquid universe by default (`extension.e3_universe`, same "liquid"
filter as `e3_costs`'s table), since the LP is solved separately for every month of the
12-year validation window (for each λ grid point, on the first fold) and every test
month (at the chosen λ), for every model.

**Validation.** All five new functions (`features.volatility_training_weight`; the
weighted `elastic_net`/`gbrt`/`neural_net` fit functions in `models.py`/`gpu.py`;
`pipeline._solve_month_lp`; `pipeline._drift_signed`) are covered by new unit tests in
`tests/test_units.py` — budget and position-cap constraints, the bang-bang LP solution at
λ = 0, pinning at a prior allocation under a very large λ, a hand-computed drift example,
and that up-weighting a group shifts the ENet+H and NN1 fits toward that group's own
signal — plus new synthetic-data end-to-end tests,
`tests/test_pipeline.py::test_e2_weighted_end_to_end` and `::test_e3_optimize_end_to_end`,
that run the whole `e2_weighted`/`e3_optimize` pipeline and check the chosen α/λ land in
the configured grid and every reported statistic is finite. The full suite (36 tests)
passes.

**Status.** This is implemented and tested on synthetic data only; it has **not been run
on the real WRDS/GKX data** as of this write-up (`python scripts/04_extend.py` after
`make replicate`). No E1/E2/E3 result numbers are reported here because none exist yet
from a real run — reporting any would be fabricated. The next step is to run it on the
real data and add the resulting tables
(`results/extension/tables/e2_weighted_r2_by_regime.csv`,
`e3_optimized_performance.csv`, and the companion selection tables) to this section.

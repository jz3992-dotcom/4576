# Replicating Gu, Kelly and Xiu (2020): Empirical Asset Pricing via Machine Learning

IEOR 4576 Data-Driven Methods in Finance — Group 15
Ziyang Zhang (zz3401), Xiaopei Feng (xf2299), Jingrui Zhang (jz3992)

Paper: Shihao Gu, Bryan Kelly and Dacheng Xiu, "Empirical Asset Pricing via Machine
Learning", *Review of Financial Studies* 33(5), 2020, 2223–2273 (GKX below).

We reproduce three of the paper's models — **ENet+H** (elastic net, Huber loss),
**GBRT+H** (gradient-boosted trees, Huber loss) and **NN1** (one-hidden-layer neural net) —
on the authors' own characteristic file, with the paper's 920 covariates, sample split,
annual refits and Table A.5 hyperparameter grids, over the 1987–2016 test period.
The full write-up is [`report/replication_report.md`](report/replication_report.md).

## Headline results (1987–2016, 360 test months, 2,508,755 stock-months per model)

Monthly out-of-sample R² (%), pooled over all test stock-months, against a zero forecast as in GKX:

| Model | All | Top 1000 | Bottom 1000 | GKX Table 1 (All / Top / Bottom) |
|---|---|---|---|---|
| ENet+H | 0.18 | 0.04 | 0.28 | 0.11 / 0.25 / 0.20 |
| GBRT+H | −0.14 | −0.43 | −0.05 | 0.34 / 0.52 / 0.32 |
| NN1 | 0.44 | 0.28 | 0.66 | 0.33 / 0.49 / 0.38 |

- ENet+H and NN1 reproduce the paper's full-sample R² (both at or above GKX) and the
  ranking NN1 > ENet+H (Diebold–Mariano 2.35, p = 0.02; GKX Table 3: 1.73).
- GBRT+H does **not** reproduce: its R² is negative. See "Known differences" below.
- Value-weighted top-minus-bottom decile portfolio, gross: NN1 2.45%/month, annualized
  Sharpe 1.56; ENet+H 0.99%/month, Sharpe 0.62; GBRT+H −0.17%/month.

## Setup: reproduce the results in your own environment

### 1. Requirements

- Python ≥ 3.10 (we used 3.11). All dependencies are in `pyproject.toml`
  (numpy, pandas ≥ 2, pyarrow, scikit-learn, lightgbm ≥ 4, torch ≥ 2, statsmodels,
  matplotlib, pyyaml, wrds, psutil).
- Hardware for the full run: ≥ 32 GB RAM (GBRT+H on the largest window), ~30 GB free disk.
  An NVIDIA GPU is optional: with `compute.device: auto` ENet+H and NN1 run on CUDA if
  available and on the CPU code otherwise (same estimators; slower).
- Data access: a WRDS account (CRSP) — or the files we list below — and the GKX
  characteristic file, which is public.

### 2. Install

```bash
git clone <this repo> && cd gkx-vol-regimes
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# GPU only: install the CUDA build of PyTorch first, e.g.
#   pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
python scripts/check_env.py      # prints package versions, GPU, and which inputs are present
make test                        # 36 tests on synthetic data, about 1 minute, no data needed
```

### 3. Put the raw data in `data/raw/` (not committed; never edited)

| File | Source | What it is |
|---|---|---|
| `datashare.csv` | Dacheng Xiu's homepage, "datashare.zip" (GKX data) | 94 characteristics + `sic2`, already lagged by the authors |
| `crsp_msf_web.csv.gz` | WRDS web query, CRSP Monthly Stock File, 1957-01 to 2016-12, all NYSE/AMEX/NASDAQ stocks; variables PERMNO, date, SHRCD, EXCHCD, SICCD, DLSTCD, DLRET, PRC, VOL, RET, SHROUT, RETX, vwretd | returns and delisting returns |
| `ff_monthly.csv` | Kenneth French data library, monthly factors; columns `dateff, mktrf, rf` | 1-month T-bill rate |
| `goyal_monthly.csv` | Amit Goyal's website, monthly predictor data; columns `yyyymm, price, d12, e12, b/m, tbl, AAA, BAA, lty, ntis, svar` | 8 Welch–Goyal macro predictors |

Alternative to the CRSP web extract and the FF file: `make data` (`scripts/01_get_data.py`)
downloads CRSP and the risk-free rate with the `wrds` Python package (asks for your WRDS
login) and writes parquet files that step 02 also accepts.

### 4. Run

```bash
make dataset      # 00 + 02: datashare.csv -> parquet; build data/processed/panel.parquet (~30 min)
make replicate    # 03: ENet+H, GBRT+H, NN1, 30 annual refits each, then all tables
```

or simply `make all` (= `dataset` + `replicate`). Step 03 saves one checkpoint per model
and test year in `results/predictions/checkpoints/`; rerunning resumes from them. The three
models can run in parallel in separate terminals, then one merge call writes the tables:

```bash
python scripts/03_replicate.py --models gbrt     # CPU, all cores
python scripts/03_replicate.py --models nn       # GPU if available
python scripts/03_replicate.py --models enet     # GPU if available
python scripts/03_replicate.py --models enet gbrt nn   # merge -> results/replication/tables
```

Quick check before the full run: `python scripts/03_replicate.py --max-years 1` (test year
1987 only). Our full run took about 3 hours wall time with the three models in parallel
(RTX 5090, 32 cores, 68 GB RAM): ENet+H 2.7 h and NN1 1.9 h on the GPU, GBRT+H 2.9 h on CPU.

All parameters (sample, splits, grids, seed) live in `configs/config.yaml`. Do not change
the `models` section if you want the paper's specification.

## Results map

| Output | Content |
|---|---|
| `results/replication/tables/table1_r2_oos.csv` | R²_OOS all / top 1000 / bottom 1000, with GKX Table 1 values |
| `results/replication/tables/diebold_mariano_vs_enet.csv` | DM tests (Newey–West) vs ENet+H |
| `results/replication/tables/decile_spread_performance.csv` | Value-weighted decile long–short, gross and with flat costs |
| `results/replication/tables/tuning_log.csv` | Validation MSE of every grid point, every refit (510 rows) |
| `results/replication/figures/volatility_regimes.png` | Market volatility σ_t and regimes (used by the extension) |
| `results/logs/full_run_20261102/` | Logs of the run that produced these tables |
| `docs/reproduction_audit/` | Independent recomputation of R² and the implementation audit |
| `docs/input_audit.md` | Our inputs vs the paper, item by item |
| `report/replication_report.md` | Write-up |

The prediction files (`results/predictions/`, 6 GB) are not committed; they are rebuilt by
`make replicate`.

## Specification (what follows the paper)

- **Inputs.** 94 characteristics (GKX Table A.6) from the authors' file, ranked each month
  to [−1, 1], missing values set to the monthly median; 8 Welch–Goyal macro predictors
  (dp, ep, bm, ntis, tbl, tms, dfy, svar); covariates z = (1, macro) ⊗ characteristics
  (94 × 9) plus 74 SIC2 dummies = 920 (GKX eq. 21). Target: monthly CRSP return including
  delisting return, minus the T-bill rate. March 1957 – December 2016, all stocks on NYSE,
  AMEX and NASDAQ (3,759,996 stock-months).
- **Splits.** Training 1957–1974, validation 1975–1986, test 1987–2016; refit every year
  with an expanding training window and a 12-year rolling validation window. Tuning uses
  validation MSE only.
- **Models (Internet Appendix Table A.5).** ENet+H: Huber ξ = 99.9% quantile, ρ = 0.5,
  λ ∈ {1e−4, …, 1e−1} (7 points), accelerated proximal gradient. GBRT+H: Huber, depth
  {1, 2}, learning rate {0.01, 0.1}, every tree count 1–1000 scored on validation
  (LightGBM). NN1: 32 ReLU units, batch norm, L1 ∈ {1e−5, 1e−4, 1e−3}, learning rate
  {0.001, 0.01}, batch 10,000, 100 epochs, patience 5, Adam, ensemble of 10 seeds.

## Known differences from the paper (documented, not corrected in this run)

1. **NN1 layer order.** `models._make_net` uses Linear → BatchNorm → ReLU; our audit reads
   Internet Appendix B.3 as batch normalization after the ReLU.
2. **Rank transform.** We map ranks with 2(rank−1)/(N−1) − 1; Appendix A.1 gives
   2·rank/(N+1) − 1. The two differ only at the ends of each cross-section.
3. **GBRT+H.** LightGBM uses histogram split search (255 bins) instead of an exact
   threshold search. The other documented gap -- its Huber gradient was clip(residual, ±ξ)
   rather than the paper's 2·clip(residual, ±ξ) -- is now **fixed**: `models.gbrt.objective:
   exact_huber` (the default) trains with a custom LightGBM objective matching the paper's
   gradient exactly. We also proved this gap was never the cause of the negative R²: under
   LightGBM's default `lambda_l2=0`, rescaling (grad, hess) by a constant leaves every leaf's
   Newton step unchanged, so the old and new objectives train identical trees (see
   `tests/test_units.py` and `scripts/ablate_gbrt.py`, and `report/replication_report.md`
   §5.3). Validation still picks very few trees; the histogram approximation and the real
   cause of the negative R² remain open -- `scripts/ablate_gbrt.py` is the tool to run on
   the real data to narrow it down further.
4. **Data versions.** The posted characteristic file is a later version ("UPDATED June
   2021"): 5,237 stocks per month on average vs "exceeding 6,200" in the paper. Goyal's
   macro file is the 2025 vintage.
5. **Not stated in the paper, our choice.** Missing DLRET flagged, not set to zero;
   missing `sic2` (6.8% of rows) → all dummies zero; ξ = 99.9% quantile of |excess return|
   in the training sample; each ENet covariate scaled by its training s.d.
6. **Costs.** No daily CRSP data were used, so the spread-based cost rows equal gross;
   flat costs of 5 and 10 bps are reported.

Details: `docs/reproduction_audit/` and `docs/input_audit.md`.

## Layout

```
configs/config.yaml   all parameters (sample, splits, Table A.5 grids, seed, compute device)
src/gkx/              data.py, features.py, panel.py, models.py, gpu.py, evaluation.py,
                      pipeline.py, plotting.py, paths.py (project-relative paths)
scripts/              00_csv_to_parquet → 01_get_data → 02_build_dataset → 03_replicate → 04_extend
                      ablate_gbrt.py diagnoses GBRT+H's negative R2 on one real test year
tests/                unit tests and an end-to-end run on synthetic data
notebooks/            exploration only
results/              generated; tables and figures above are committed
report/               write-up
docs/                 input audit, reproduction audit
```

## Extensions (E1–E3)

`scripts/04_extend.py` runs the three extensions proposed for the course project's next
stage, after `make replicate` (it reads `results/predictions/baseline_{test,val}.parquet`).
This codebase's own function names (`e2_*`) predate the final numbering in the proposal, so
the mapping is:

| Proposal | What it changes | Function | Chosen via |
|---|---|---|---|
| **E1** — feature specification (eq. 4) | Augments the covariates with 94 interactions σ̃_t · c_{i,t,k} (σ standardized on pre-test-year history only), refits all three models | `pipeline.e2_models` / `e2_summary` (named `e2_*` here for historical reasons) | n/a (always on/off per `extension.e2_interactions`) |
| **E2** — estimation objective (eq. 5–6) | Replaces the unweighted training loss with a volatility-weighted one, w_t(α) = (1+α·High_t)/mean, applied consistently to ENet+H, GBRT+H and NN1 (weighted mini-batch loss for NN1); α=0 reproduces the unweighted baseline exactly | `pipeline.e2_weighted` / `e2_weighted_summary` | α chosen once per model from `extension.e2_alpha_grid` by validation MSE on the first test year's fold |
| **E3** — decision model (eq. 7–8) | Replaces the fixed decile sort with a per-month turnover-penalized long–short LP: `max wᵀr̂ − λΣc_i\|w_i−w_i^{pre}\|` s.t. long/short legs each sum to ±1 and `\|w_i\| ≤` a predeclared cap; λ=0 is the required "unpenalized optimization" comparator | `pipeline.e3_optimize` (`pipeline._solve_month_lp`, solved with `scipy.optimize.linprog`) | λ chosen once per model from `extension.e3_lambda_grid` by net-of-cost annualized Sharpe on the first validation fold |

Two additional, proposal-*optional* robustness checks already existed in this codebase and
are kept as supplementary, not as a replacement for E2/E3 above:
- `extension.e2_regime_specific` (inside `e2_models`): separate models trained only on
  high- or low-volatility training *months* (a row filter) — a cruder idea than the
  weighted loss, kept only as a sanity check.
- `pipeline.e3_costs`: the original GKX-style decile portfolio with a buffer/no-trade rule
  and forecast smoothing to cut turnover. This remains the benchmark that E3's LP-based
  optimization (`e3_optimize`) is compared against; it does not replace it.

Per the proposal's own feasibility allowance, `e3_optimize` runs on the liquid subset by
default (NYSE size percentile cutoff, same universe as `e3_costs`'s "liquid" rows;
`extension.e3_universe: full` switches to the whole cross-section). All settings
(`e2_alpha_grid`, `e3_lambda_grid`, `e3_position_cap`, `e3_universe`) live in
`configs/config.yaml` under `extension:`.

```bash
python scripts/04_extend.py                      # all of E1 + E2 (both variants) + E3 (both variants)
python scripts/04_extend.py --skip e2 e3          # only E1 and the new E2/E3
```

This has been implemented and is covered by unit and synthetic-data end-to-end tests
(`tests/test_units.py`, `tests/test_pipeline.py::test_e2_weighted_end_to_end`,
`::test_e3_optimize_end_to_end`), but **has not yet been run on the real WRDS/GKX data** —
that run (`python scripts/04_extend.py` after `make replicate`) and the resulting tables
and write-up are the remaining step before this extension can be reported with real
numbers.

# Input audit against GKX (2020)

Sources checked: the RFS article (`ML.pdf` from Dacheng Xiu's homepage), the Internet
Appendix (`ML_supp.pdf`, Table A.5 and Appendix B), the readme of the posted
characteristic file (`datashare.zip`, "UPDATED June 2021"), and the authors' public
simulation code (github.com/xiubooth/ML_Codes).

## Identical to the paper

| Item | Paper | Ours | How verified |
|---|---|---|---|
| Characteristics | 94 (Table A.6) | 94 from the authors' posted file | all 94 names match Table A.6 |
| Characteristic lags | monthly ≥1, quarterly ≥4, annual ≥6 months; already applied in the file | row dated M paired with the return of month M | `mom1m` of row M equals CRSP RET of M−1 in 98.0% of rows (corr 0.935); `mvel1` equals ME of M−1 within 0.1% in 99.9%; both uncorrelated with RET of M |
| Rank transform | cross-sectional rank each month mapped to [−1, 1] (fn. 29) | same | unit test |
| Missing values | cross-sectional median each month (fn. 30) | same | unit test |
| Industry dummies | 74, first two SIC digits | 74 from `sic2` in the file | count |
| Macro predictors | 8 Welch–Goyal: dp, ep, bm, ntis, tbl, tms, dfy, svar (fn. 31: Goyal's website) | same 8, Goyal's monthly file; dp = log D12 − log P, ep = log E12 − log P, tms = lty − tbl, dfy = BAA − AAA | value check |
| Covariates | z = x_t ⊗ c_{i,t} with x_t = (1, 8 macro), plus 74 dummies = 920 (eq. 21) | same, built on demand in batches | unit tests: layout, explicit vs. factorized |
| Target | monthly excess return over the T-bill rate | CRSP RET − FF 1-month T-bill rate | — |
| Sample | March 1957 – December 2016, NYSE/AMEX/NASDAQ, no price, share-code, or industry filter (fn. 28) | same | 718 return months |
| Splits | train 1957–1974, validation 1975–1986, test 1987–2016; refit yearly, expanding train, 12-year rolling validation | same | unit test |
| ENet+H | Huber, ρ = 0.5, λ ∈ (1e−4, 1e−1), accelerated proximal gradient (App. Algorithm 1) | same; λ grid of 7 points in that range | solver unit tests |
| GBRT+H | Huber, depth 1–2, #trees 1–1000, LR {0.01, 0.1}; g₀ = 0 (Algorithm 4) | same (LightGBM); every tree count scored on validation | — |
| NN1 | 32 ReLU units, batch norm, L1 ∈ (1e−5, 1e−3), LR {0.001, 0.01}, batch 10,000, 100 epochs, patience 5, Adam defaults, ensemble 10, l2 loss | same; L1 grid {1e−5, 1e−4, 1e−3} | — |

## Not identical, and why

| Item | Paper | Ours | Reason |
|---|---|---|---|
| Stocks per month | "exceeding 6,200" | 5,237 (29,916 stocks; paper: "almost 30,000") | Our panel equals the posted file row for row. The full CRSP monthly file for 1957-03 to 2016-12 has only 5,608 rows per month (5,318 on the three exchanges), so 6,200 cannot be reproduced from CRSP. The posted file is a later version ("UPDATED June 2021"). |
| Macro data vintage | Goyal's data as of ~2018 | Goyal's 2025 file | Older vintages are not posted; later revisions of ntis/svar are possible. |
| Delisting returns | not mentioned | (1+RET)(1+DLRET)−1; missing DLRET flagged, not filled | paper silent |
| Missing `sic2` | not mentioned | 6.8% of rows: all dummies zero | paper silent |
| Huber ξ | "99.9% quantile" | 99.9% quantile of \|excess return\| in the training sample | table does not say of what |
| ENet covariate scaling | not mentioned | each covariate divided by its training s.d.; intercept = training mean | follows the authors' simulation code (MC_Reg.m) |
| Grid points | ranges only for λ (ENet) and L1 (NN) | 7 and 3 log-spaced points | table gives ranges |
| NN output layer init | not mentioned | zero (starts at the zero forecast) | numerical stability |

## Compute (measured on fold 1987, scaled by rows over all 30 folds)

| Model | Measured | Full-spec estimate on this machine (2 CPU, 7 GB) |
|---|---|---|
| ENet+H | 0.15 s / iteration at 477k rows | ~10–85 h depending on iterations to converge |
| GBRT+H | 0.93 s / tree; 5.2 GB already at the smallest fold | ~100 h; later folds exceed 7 GB |
| NN1 | 12 s / epoch | ~240 h (10 seeds × 6 grid points × ~20 epochs) |

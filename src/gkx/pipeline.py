"""Replication and extension workflows. Scripts 03/04 are thin wrappers around these."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gkx import data, features, models, paths
from gkx import evaluation as ev
from gkx.config import get_logger

log = get_logger("pipeline")

# GKX (2020) Table 1, monthly OOS R^2 (%): all, top 1000, bottom 1000.
# Their ENet and GBRT use Huber loss (+H); NN1 is the one-hidden-layer network.
GKX_TABLE1 = {
    "enet": ("ENet+H", 0.11, 0.25, 0.20),
    "gbrt": ("GBRT+H", 0.34, 0.52, 0.32),
    "nn": ("NN1", 0.33, 0.49, 0.38),
}
META = ["permno", "month", "ret_month", "exret", "ret_next", "me", "exchcd", "spread"]


# ---------------------------------------------------------------- io
def load_inputs(cfg: dict):
    """Return (meta, design, char_cols, {window: sigma series})."""
    from gkx import panel as panel_io

    meta, design, char_cols = panel_io.load_design()
    sig = {}
    for w in (cfg["regime"]["window_months"], 6):
        s = data.load(paths.PROCESSED / f"sigma_{w}m.parquet")
        sig[w] = s.set_index("month")["sigma"]
    return meta, design, char_cols, sig


def with_meta(preds: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    return preds.merge(meta[META], on=["permno", "month", "ret_month"], how="left")


def _save_table(df: pd.DataFrame, folder, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / f"{name}.csv", index=False)
    log.info("table %s/%s.csv", folder.name, name)


# ---------------------------------------------------------------- portfolios
def decile_portfolio(df: pd.DataFrame, cfg: dict, signal: str = "yhat",
                     buffer: bool = False, universe: pd.Series | None = None) -> pd.DataFrame:
    p = cfg["portfolio"]
    d = df if universe is None else df[universe]
    d = d.assign(group=ev.assign_groups(d, signal, p["n_groups"]))
    if buffer:
        d = ev.buffered_legs(d, p["n_groups"], p["buffer_exit_groups"])
    else:
        d = d.assign(long=d["group"] == p["n_groups"], short=d["group"] == 1)
    w = ev.leg_weights(d, p["weighting"])
    return ev.portfolio_returns(w)


def _costs(res: pd.DataFrame, cfg: dict, **labels) -> pd.DataFrame:
    t = ev.cost_table(res, cfg["portfolio"]["flat_costs_bps"], cfg["portfolio"]["annualize_sharpe"])
    for k, v in labels.items():
        t.insert(0, k, v)
    return t


# ---------------------------------------------------------------- replication
def replicate(meta, design, cfg, model_names, splits=None):
    all_preds, all_val, tuning = [], [], []
    for m in model_names:
        p, t, v = models.run_rolling(meta, design, m, cfg, splits=splits, return_val=True,
                                     checkpoint_dir=paths.PREDICTIONS / "checkpoints")
        all_preds.append(p)
        all_val.append(v)
        tuning.append(t)
    preds = with_meta(pd.concat(all_preds, ignore_index=True), meta)
    val_preds = with_meta(pd.concat(all_val, ignore_index=True), meta)
    paths.PREDICTIONS.mkdir(parents=True, exist_ok=True)
    data.save(preds, paths.PREDICTIONS / "baseline_test.parquet")
    data.save(val_preds, paths.PREDICTIONS / "baseline_val.parquet")
    _save_table(pd.concat(tuning, ignore_index=True), paths.REPL_TABLES, "tuning_log")

    acc = ev.accuracy_table(preds, cfg, regime_col=None)
    n = cfg["evaluation"]["size_subsamples"]
    gkx = pd.DataFrame([{"model": k, "gkx_label": v[0], "all": v[1], f"top{n}": v[2],
                         f"bottom{n}": v[3]} for k, v in GKX_TABLE1.items()])
    gkx = gkx.melt(id_vars=["model", "gkx_label"], var_name="sample", value_name="gkx_r2_pct")
    acc = acc.merge(gkx, on=["model", "sample"], how="left")
    _save_table(acc, paths.REPL_TABLES, "table1_r2_oos")

    mse = ev.monthly_mse(preds)
    lags = cfg["evaluation"]["newey_west_lags"]
    if "enet" in mse:
        dm = pd.DataFrame([ev.diebold_mariano(mse, "enet", m, lags)
                           for m in mse.columns if m != "enet"])
        _save_table(dm, paths.REPL_TABLES, "diebold_mariano_vs_enet")

    port = pd.concat([_costs(decile_portfolio(g, cfg), cfg, model=m)
                      for m, g in preds.groupby("model")], ignore_index=True)
    _save_table(port, paths.REPL_TABLES, "decile_spread_performance")
    return preds, val_preds


# ---------------------------------------------------------------- extensions
def e1_regimes(preds, sigma, cfg, label="12m", folder=None):
    folder = folder or paths.EXT_TABLES
    pr = features.attach_regimes(preds, sigma, cfg)
    _save_table(ev.accuracy_table(pr, cfg, "high"), folder, f"e1_r2_by_regime_{label}")

    mse = ev.monthly_mse(pr)
    high = pr.drop_duplicates("ret_month").set_index("ret_month")["high"]
    lags = cfg["evaluation"]["newey_west_lags"]
    if "enet" in mse:
        reg = pd.DataFrame([ev.regime_regression(mse, high, "enet", m, lags)
                            for m in mse.columns if m != "enet"])
        _save_table(reg, folder, f"e1_regime_regression_{label}")

    rows = []
    for m, g in pr.groupby("model"):
        res = decile_portfolio(g, cfg)
        reg_m = g.drop_duplicates("month").set_index("month")["high"]
        for state, name in ((1, "high_vol"), (0, "low_vol")):
            sub = res[res.index.map(reg_m) == state]
            if sub["turnover"].notna().sum() > 1:
                rows.append(_costs(sub, cfg, model=m, regime=name))
    if rows:
        _save_table(pd.concat(rows, ignore_index=True), folder, f"e1_portfolio_by_regime_{label}")
    return pr


def e2_models(meta, design, sigma, cfg, model_names, splits=None):
    """Market-volatility interaction features -- this is the proposal's **E1**
    (feature-specification modification, eq. 4), named ``e2_*`` here for historical
    reasons inside this codebase; see ``report/replication_report.md`` for the mapping.
    Appends the 94 interaction features sigma_t * c_{i,t,k} (sigma standardized on
    pre-test-year history only) to the macro vector, so the covariates gain the block
    sigma_t * c (GKX's 920 + 94), and refits all three models on identical splits.

    Also runs an extra, proposal-optional variant (``extension.e2_regime_specific``):
    separate models trained only on high- or low-volatility training MONTHS (a subset
    filter, not the volatility-WEIGHTED loss of the proposal's actual E2 -- that is
    implemented separately in :func:`e2_weighted`). Kept as a supplementary robustness
    check, not one of the proposal's required extensions."""
    hs = cfg["regime"]["history_start"]
    out = []

    def add_sigma(dp, mp, sp):
        pre = sigma.loc[: pd.Period(f"{sp.test_year - 1}-12", "M")].dropna()
        z = ((mp["sigma"].to_numpy() - pre.mean()) / pre.std(ddof=1)).astype("float32")
        return dp.with_macro(np.nan_to_num(z)[:, None])  # pre-window months -> 0

    if cfg["extension"]["e2_interactions"]:
        for m in model_names:
            p, _ = models.run_rolling(meta, design, m, cfg, design_fn=add_sigma,
                                      splits=splits, tag=f"{m}_volx",
                                      checkpoint_dir=paths.PREDICTIONS / "checkpoints")
            out.append(p)

    if cfg["extension"]["e2_regime_specific"]:
        for m in model_names:
            for state in (0, 1):
                def keep(mp, sp, name, state=state):
                    cut = features.regime_cutoff(sigma, sp.test_year, hs)
                    return ((mp["sigma"] > cut).astype(int) == state).to_numpy()
                p, _ = models.run_rolling(meta, design, m, cfg, row_filter=keep,
                                          splits=splits, tag=f"{m}_regspec_{state}",
                                          checkpoint_dir=paths.PREDICTIONS / "checkpoints")
                p["model"] = f"{m}_regspec"
                out.append(p)
    preds = with_meta(pd.concat(out, ignore_index=True), meta)
    data.save(preds, paths.PREDICTIONS / "e2_test.parquet")
    return preds


def e2_summary(base_preds, e2_preds, sigma, cfg):
    """Accuracy summary for :func:`e2_models` (the proposal's E1 interaction features,
    plus the supplementary regime-specific variant)."""
    allp = features.attach_regimes(pd.concat([base_preds, e2_preds], ignore_index=True), sigma, cfg)
    acc = ev.accuracy_table(allp, cfg, "high")
    acc = acc[acc["sample"].isin(["all", "high_vol", "low_vol"])]
    _save_table(acc, paths.EXT_TABLES, "e2_r2_by_variant_regime")
    # gap of each nonlinear model over each Elastic Net variant, by regime (pct points)
    piv = acc.pivot(index="sample", columns="model", values="r2_oos_pct")
    rows = []
    for en in [c for c in piv.columns if c.startswith("enet")]:
        for nl in [c for c in piv.columns if not c.startswith("enet")]:
            for s in piv.index:
                rows.append({"enet_variant": en, "nonlinear": nl, "sample": s,
                             "gap_pp": piv.loc[s, nl] - piv.loc[s, en]})
    _save_table(pd.DataFrame(rows), paths.EXT_TABLES, "e2_gap_vs_enet")
    return acc


# ---------------------------------------------------------------- E2: volatility-weighted training
def e2_weighted(meta, design, sigma, cfg, model_names, splits=None):
    """The proposal's actual **E2** (estimation-objective modification, eq. 5-6):
    refit each model with training rows reweighted by
    w_t(alpha) = (1 + alpha*High_t) / mean_month(1 + alpha*High), High_t frozen on
    pre-test-year history only (:func:`gkx.features.volatility_training_weight`).
    alpha=0 is included in the grid and reproduces the unweighted baseline exactly.

    alpha is chosen ONCE per model, from ``cfg["extension"]["e2_alpha_grid"]``, by
    validation MSE on the FIRST test year's fold only -- the same convention already
    used in this codebase for the E3 smoothing weight (:func:`_choose_lambda`), to keep
    the search affordable (an annual re-search would multiply the full annual-refit
    cost by len(grid) for every model). The chosen alpha is then applied to every
    subsequent year's refit via :func:`gkx.models.run_rolling`'s ``weight_fn`` hook.
    Validation and test predictions are always evaluated unweighted."""
    hs = cfg["regime"]["history_start"]
    splits = splits or models.yearly_splits(cfg)
    grid = cfg["extension"]["e2_alpha_grid"]
    sp0 = splits[0]
    out, chosen, sel_rows = [], {}, []

    tr_mask = models.in_window(meta["ret_month"], sp0.train).to_numpy()
    va_mask = models.in_window(meta["ret_month"], sp0.val).to_numpy()
    tr_rows, va_rows = np.flatnonzero(tr_mask), np.flatnonzero(va_mask)
    dtr0, dva0 = design.take(tr_rows), design.take(va_rows)
    mtr0, mva0 = meta.iloc[tr_rows], meta.iloc[va_rows]
    ytr0 = mtr0["exret"].to_numpy("float32")
    yva0 = mva0["exret"].to_numpy("float32")

    for m in model_names:
        best_alpha, best_mse = None, np.inf
        for alpha in grid:
            w0 = features.volatility_training_weight(mtr0, sigma, sp0.test_year, hs, alpha)
            yhat_va, _, _ = models.MODELS[m](dtr0, ytr0, dva0, yva0, dva0, cfg,
                                             seed=cfg["seed"] + sp0.test_year, wtr=w0)
            mse = models._mse(yva0, yhat_va)
            sel_rows.append({"model": m, "alpha": alpha, "val_mse_fold0": mse})
            if mse < best_mse:
                best_mse, best_alpha = mse, alpha
        chosen[m] = best_alpha
        log.info("e2_weighted %s: alpha=%s (val MSE on first fold = %.6g)",
                 m, best_alpha, best_mse)

        def weight_fn(mp, sp, alpha=best_alpha):
            return features.volatility_training_weight(mp, sigma, sp.test_year, hs, alpha)

        p, _ = models.run_rolling(meta, design, m, cfg, weight_fn=weight_fn, splits=splits,
                                  tag=f"{m}_w{best_alpha:g}",
                                  checkpoint_dir=paths.PREDICTIONS / "checkpoints")
        p["model"] = f"{m}_weighted"
        out.append(p)

    preds = with_meta(pd.concat(out, ignore_index=True), meta)
    data.save(preds, paths.PREDICTIONS / "e2_weighted_test.parquet")
    _save_table(pd.DataFrame(sel_rows), paths.EXT_TABLES, "e2_alpha_selection")
    _save_table(pd.DataFrame([{"model": k, "alpha": v} for k, v in chosen.items()]),
                paths.EXT_TABLES, "e2_chosen_alpha")
    return preds


def e2_weighted_summary(base_preds, weighted_preds, sigma, cfg):
    """Accuracy summary for :func:`e2_weighted`: unweighted vs. volatility-weighted
    models, pooled and by regime -- tests whether up-weighting high-volatility months
    helps there at some cost to low-volatility accuracy, per the proposal's hypothesis."""
    allp = features.attach_regimes(pd.concat([base_preds, weighted_preds], ignore_index=True),
                                   sigma, cfg)
    acc = ev.accuracy_table(allp, cfg, "high")
    acc = acc[acc["sample"].isin(["all", "high_vol", "low_vol"])]
    _save_table(acc, paths.EXT_TABLES, "e2_weighted_r2_by_regime")
    return acc


def _choose_lambda(val_preds, cfg):
    """Pick the smoothing weight on validation forecasts of the FIRST fold only
    (return months 1975-1986), by net-of-spread Sharpe (flat 10 bps if no spreads)."""
    first = val_preds["test_year"].min()
    v = val_preds[val_preds["test_year"] == first]
    best = None
    for lam in cfg["portfolio"]["smoothing_lambda"]:
        res = decile_portfolio(v.assign(yhat_s=ev.smooth_forecasts(v, lam)), cfg, "yhat_s")
        ok = res["turnover"].notna()
        cost = res["tc_spread"] if res.loc[ok, "tc_spread"].gt(0).any() else 10e-4 * res["turnover"]
        sr = ev.performance((res["gross"] - cost)[ok])["sharpe_ann"]
        if best is None or sr > best[1]:
            best = (lam, sr)
    return best[0]


def e3_costs(preds, val_preds, sigma, cfg):
    pr = features.attach_regimes(preds, sigma, cfg)
    liquid = ev.nyse_size_filter(pr, cfg["portfolio"]["liquid_universe_nyse_pct"])
    rows, lams = [], {}
    for m, g in pr.groupby("model"):
        lam = _choose_lambda(val_preds[val_preds["model"] == m], cfg)
        lams[m] = lam
        g_s = g.assign(yhat_s=ev.smooth_forecasts(g, lam))
        reg_m = g.drop_duplicates("month").set_index("month")["high"]
        for uni_name, uni in (("full", None), ("liquid", liquid.loc[g.index])):
            for rule, kw in (("decile", {}), ("buffer", {"buffer": True}),
                             ("smoothed", {"signal": "yhat_s"})):
                res = decile_portfolio(g_s, cfg, universe=uni, **kw)
                rows.append(_costs(res, cfg, model=m, universe=uni_name, rule=rule,
                                   regime="all"))
                for state, name in ((1, "high_vol"), (0, "low_vol")):
                    sub = res[res.index.map(reg_m) == state]
                    if sub["turnover"].notna().sum() > 1:
                        rows.append(_costs(sub, cfg, model=m, universe=uni_name, rule=rule,
                                           regime=name))
    _save_table(pd.concat(rows, ignore_index=True), paths.EXT_TABLES, "e3_net_performance")
    _save_table(pd.DataFrame([{"model": k, "lambda": v} for k, v in lams.items()]),
                paths.EXT_TABLES, "e3_chosen_lambda")


# ---------------------------------------------------------------- E3: turnover-penalized optimization
def _solve_month_lp(r: np.ndarray, c: np.ndarray, w_pre: np.ndarray, lam: float,
                    cap: float) -> np.ndarray:
    """One month of the proposal's actual E3 (eq. 7-8): a turnover-penalized long-short
    optimization, solved as a linear program.

        max_w  w . r - lam * sum_i c_i |w_i - w_pre_i|
        s.t.   sum_{w_i>0} w_i = 1,  sum_{w_i<0} w_i = -1,  |w_i| <= cap

    Decomposed with w_i = w_i^+ - w_i^- (w+, w- >= 0, each capped at ``cap``) and
    |w_i - w_pre_i| = u_i + v_i (u, v >= 0, w_i - w_pre_i = u_i - v_i): at any LP
    optimum at most one of (w_i^+, w_i^-) is nonzero per i (making either nonzero when
    it need not be only wastes budget / adds unnecessary turnover cost, which an LP
    solver never does), so this exactly recovers the signed-weight problem above.
    ``cap`` is relaxed upward (to 1.5/n) when the universe is too small for the
    predeclared cap to be feasible, which only matters in the very first few years
    when the tradable universe can be small.
    """
    from scipy import sparse
    from scipy.optimize import linprog

    n = len(r)
    cap = max(cap, 1.5 / n)
    cvec = np.concatenate([-r, r, lam * c, lam * c])
    I = sparse.eye(n, format="csr")
    row_link = sparse.hstack([I, -I, -I, I], format="csr")            # w+ - w- - u + v = w_pre
    row_long = sparse.hstack([sparse.csr_matrix(np.ones((1, n))), sparse.csr_matrix((1, 3 * n))])
    row_short = sparse.hstack([sparse.csr_matrix((1, n)), sparse.csr_matrix(np.ones((1, n))),
                               sparse.csr_matrix((1, 2 * n))])
    A_eq = sparse.vstack([row_link, row_long, row_short], format="csr")
    b_eq = np.concatenate([w_pre, [1.0], [1.0]])
    bounds = [(0, cap)] * n + [(0, cap)] * n + [(0, None)] * n + [(0, None)] * n
    res = linprog(cvec, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"E3 LP failed for n={n}, lambda={lam}: {res.message}")
    return res.x[:n] - res.x[n:2 * n]


def _drift_signed(w_prev: dict, ret_next: dict) -> dict:
    """Drift last month's signed weights forward by realized returns, renormalizing
    each leg back to its $1 (long) / -$1 (short) budget -- the signed-weight twin of
    ``evaluation.portfolio_returns``'s two-positive-legs drift formula."""
    longs = {p: w * (1 + ret_next.get(p, 0.0)) for p, w in w_prev.items() if w > 0}
    shorts = {p: w * (1 + ret_next.get(p, 0.0)) for p, w in w_prev.items() if w < 0}
    out = {}
    sL = sum(longs.values())
    if sL > 0:
        out.update({p: v / sL for p, v in longs.items()})
    sS = sum(shorts.values())
    if sS < 0:
        k = -1.0 / sS
        out.update({p: v * k for p, v in shorts.items()})
    return out


def _run_e3_opt(df: pd.DataFrame, lam: float, cap: float, universe: pd.Series | None = None,
                min_names: int = 10) -> pd.DataFrame:
    """Chronological month-by-month backtest of the E3 LP, carrying the drifted
    pre-trade position forward exactly as the decile-portfolio code does. Returns one
    row per month with gross return, one-way turnover and realized cost (the first
    formation month has NaN turnover/cost, same convention as ``portfolio_returns``)."""
    df = df.sort_values("month")
    months = sorted(df["month"].unique())
    w_prev: dict = {}
    rows = []
    for mo in months:
        g = df[df["month"] == mo]
        if universe is not None:
            g = g[universe.reindex(g.index, fill_value=False)]
        if len(g) < min_names:
            continue
        r = g["yhat"].to_numpy(dtype="float64")
        spread = g["spread"].to_numpy(dtype="float64")
        med = np.nanmedian(spread)
        spread = np.where(np.isnan(spread), 0.0 if np.isnan(med) else med, spread)
        c = spread / 2.0
        permnos = g["permno"].to_numpy()
        w_pre_arr = np.array([w_prev.get(p, 0.0) for p in permnos])
        w = _solve_month_lp(r, c, w_pre_arr, lam, cap)
        is_first = len(rows) == 0
        dw = np.abs(w - w_pre_arr)
        ret_next = dict(zip(permnos, g["ret_next"].fillna(0.0).to_numpy()))
        rows.append({"month": mo,
                     "gross": float(np.dot(w, g["ret_next"].fillna(0.0).to_numpy())),
                     "turnover": np.nan if is_first else float(dw.sum()),
                     "cost": np.nan if is_first else float((c * dw).sum())})
        w_prev = _drift_signed(dict(zip(permnos, w)), ret_next)
    return pd.DataFrame(rows).set_index("month")


def _choose_lambda_opt(val_preds_one_model: pd.DataFrame, cfg: dict):
    """Pick lambda on the FIRST validation fold only (same convention as
    ``_choose_lambda``), by net-of-cost annualized Sharpe. Returns (chosen lambda,
    a table of every grid point's Sharpe for the report)."""
    p = cfg["extension"]
    first = val_preds_one_model["test_year"].min()
    v = val_preds_one_model[val_preds_one_model["test_year"] == first]
    cap = p["e3_position_cap"]
    rows, best = [], None
    for lam in p["e3_lambda_grid"]:
        res = _run_e3_opt(v, lam, cap)
        ok = res["turnover"].notna()
        net = (res["gross"] - res["cost"])[ok]
        sr = ev.performance(net)["sharpe_ann"] if ok.sum() > 1 else np.nan
        rows.append({"lambda": lam, "sharpe_ann_net": sr})
        if best is None or (not np.isnan(sr) and sr > best[1]):
            best = (lam, sr)
    if best is None:
        best = (p["e3_lambda_grid"][0], np.nan)
    return best[0], pd.DataFrame(rows)


def e3_optimize(preds, val_preds, sigma, cfg):
    """The proposal's actual **E3** (decision-model modification, eq. 7-8): replace the
    fixed decile rule with a per-month turnover-penalized long-short optimization
    (:func:`_solve_month_lp`), solved sequentially so each month's pre-trade position
    reflects the PREVIOUS month's optimized (not decile) holdings.

    lambda is chosen once per model on the first validation fold
    (:func:`_choose_lambda_opt`) from ``cfg["extension"]["e3_lambda_grid"]``; lambda=0
    is included and is the "unpenalized optimization comparator" the proposal asks for,
    while the existing decile portfolio (:func:`e3_costs`) remains the GKX-style
    trading benchmark. Runs on the liquid universe by default
    (``cfg["extension"]["e3_universe"]``) to control the LP solve count, as the
    proposal's section 4 explicitly allows for E3.
    """
    if not cfg["extension"].get("e3_optimize", False):
        return None
    p = cfg["extension"]
    cap = p["e3_position_cap"]
    uni_name = p.get("e3_universe", "liquid")
    pr = features.attach_regimes(preds, sigma, cfg)
    liquid = ev.nyse_size_filter(pr, cfg["portfolio"]["liquid_universe_nyse_pct"])
    rows, lam_rows, lams = [], [], {}
    for m, g in pr.groupby("model"):
        vm = val_preds[val_preds["model"] == m]
        lam, sel = _choose_lambda_opt(vm, cfg)
        lams[m] = lam
        sel.insert(0, "model", m)
        lam_rows.append(sel)
        log.info("e3_optimize %s: lambda=%s", m, lam)

        uni = liquid.loc[g.index] if uni_name == "liquid" else None
        res = _run_e3_opt(g, lam, cap, universe=uni)
        reg = g.drop_duplicates("month").set_index("month")["high"]

        def _row(sub, regime):
            ok = sub["turnover"].notna()
            if ok.sum() < 2:
                return None
            net = sub["gross"] - sub["cost"]
            perf = ev.performance(sub["gross"][ok])
            perf_net = ev.performance(net[ok])
            return {"model": m, "lambda": lam, "universe": uni_name, "regime": regime,
                   "sharpe_ann_gross": perf["sharpe_ann"], "mean_monthly_gross": perf["mean_monthly"],
                   "sharpe_ann_net": perf_net["sharpe_ann"], "mean_monthly_net": perf_net["mean_monthly"],
                   "max_drawdown_net": perf_net["max_drawdown"],
                   "avg_turnover": float(sub.loc[ok, "turnover"].mean()), "n_months": int(ok.sum())}

        row = _row(res, "all")
        if row:
            rows.append(row)
        for state, name in ((1, "high_vol"), (0, "low_vol")):
            sub = res[res.index.map(reg) == state]
            row = _row(sub, name)
            if row:
                rows.append(row)
    _save_table(pd.DataFrame(rows), paths.EXT_TABLES, "e3_optimized_performance")
    _save_table(pd.concat(lam_rows, ignore_index=True), paths.EXT_TABLES, "e3_lambda_selection")
    _save_table(pd.DataFrame([{"model": k, "lambda": v} for k, v in lams.items()]),
                paths.EXT_TABLES, "e3_optimized_chosen_lambda")
    return pd.DataFrame(rows)

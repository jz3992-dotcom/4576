"""Forecast statistics, tests, portfolios, turnover, and trading costs.

All functions take a prediction panel with at least
permno, month (t), ret_month (t+1), exret (target), yhat.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


# ---------------------------------------------------------------- forecast accuracy
def r2_oos(y, yhat) -> float:
    """Pooled R^2 against a zero forecast: 1 - sum (y - yhat)^2 / sum y^2."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(1 - np.sum((y - yhat) ** 2) / np.sum(y ** 2))


def rmse(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def size_subsample_mask(df: pd.DataFrame, n: int, top: bool) -> pd.Series:
    """Top or bottom n stocks by market equity at t, each month."""
    r = df.groupby("month")["me"].rank(ascending=not top, method="first")
    return r <= n


def accuracy_table(df: pd.DataFrame, cfg: dict, regime_col: str | None = "high") -> pd.DataFrame:
    """R2_OOS (%) and RMSE by model for all / top-N / bottom-N and, optionally, by regime.

    Each subsample uses its own numerator and denominator.
    """
    n = cfg["evaluation"]["size_subsamples"]
    rows = []
    for model, g in df.groupby("model"):
        subs = {"all": pd.Series(True, index=g.index),
                f"top{n}": size_subsample_mask(g, n, True),
                f"bottom{n}": size_subsample_mask(g, n, False)}
        if regime_col is not None and regime_col in g:
            subs["high_vol"] = g[regime_col] == 1
            subs["low_vol"] = g[regime_col] == 0
        for name, m in subs.items():
            s = g[m]
            rows.append({"model": model, "sample": name,
                         "r2_oos_pct": 100 * r2_oos(s.exret, s.yhat),
                         "rmse": rmse(s.exret, s.yhat), "n_stock_months": len(s),
                         "n_months": s["ret_month"].nunique()})
    return pd.DataFrame(rows)


def monthly_mse(df: pd.DataFrame) -> pd.DataFrame:
    """MSE_{m,t} = mean over stocks of (y - yhat)^2, one row per model x ret_month."""
    e = df.assign(se=(df["exret"] - df["yhat"]) ** 2)
    return e.groupby(["model", "ret_month"])["se"].mean().unstack("model")


def nw_lags(T: int, setting="auto") -> int:
    return int(np.floor(4 * (T / 100) ** (2 / 9))) if setting == "auto" else int(setting)


def _hac_ols(y: pd.Series, X: pd.DataFrame, lags: int):
    return sm.OLS(y.astype(float), X.astype(float)).fit(cov_type="HAC",
                                                         cov_kwds={"maxlags": lags})


def diebold_mariano(mse: pd.DataFrame, base: str, other: str, lags="auto") -> dict:
    """d_t = MSE_base,t - MSE_other,t; DM = mean(d) / NW s.e. Positive -> ``other`` better.

    Uses months where both models have forecasts for the same stocks (caller's job to
    align the cross-sections before computing ``mse``).
    """
    d = (mse[base] - mse[other]).dropna()
    res = _hac_ols(d, pd.DataFrame({"const": 1.0}, index=d.index), nw_lags(len(d), lags))
    return {"base": base, "model": other, "mean_d": float(res.params["const"]),
            "dm_stat": float(res.tvalues["const"]), "p_value": float(res.pvalues["const"]),
            "n_months": len(d)}


def regime_regression(mse: pd.DataFrame, high: pd.Series, base: str, other: str,
                      lags="auto") -> dict:
    """d_{m,t} = alpha + beta * High_t + u_t with Newey-West s.e.

    ``high`` is indexed by ret_month (the regime of the forecast month t = ret_month - 1).
    """
    d = (mse[base] - mse[other]).rename("d").to_frame().join(high.rename("high")).dropna()
    if d["high"].nunique() < 2:  # no variation in the regime: beta not identified
        return {"base": base, "model": other, "alpha": float(d["d"].mean()), "alpha_t": np.nan,
                "beta": np.nan, "beta_t": np.nan, "beta_p": np.nan, "n_months": len(d),
                "n_high": int(d["high"].sum())}
    X = sm.add_constant(d[["high"]], has_constant="add")
    res = _hac_ols(d["d"], X, nw_lags(len(d), lags))
    return {"base": base, "model": other,
            "alpha": float(res.params["const"]), "alpha_t": float(res.tvalues["const"]),
            "beta": float(res.params["high"]), "beta_t": float(res.tvalues["high"]),
            "beta_p": float(res.pvalues["high"]), "n_months": len(d),
            "n_high": int(d["high"].sum())}


# ---------------------------------------------------------------- portfolios
def assign_groups(df: pd.DataFrame, signal: str = "yhat", n: int = 10) -> pd.Series:
    """Decile 1 (lowest signal) to n (highest) within each month."""
    pct = df.groupby("month")[signal].rank(method="first", pct=True)
    return np.ceil(pct * n).clip(1, n).astype(int)


def buffered_legs(df: pd.DataFrame, n: int = 10, exit_groups: int = 3) -> pd.DataFrame:
    """Buffer rule: enter a leg in the extreme decile, exit only when the stock leaves
    the extreme ``exit_groups`` deciles. Returns df with boolean columns long, short."""
    df = df.sort_values(["month", "permno"]).copy()
    df["long"], df["short"] = False, False
    prev_long, prev_short = set(), set()
    for m, g in df.groupby("month", sort=True):
        grp = g["group"]
        keep_l = g["permno"].isin(prev_long) & (grp > n - exit_groups)
        keep_s = g["permno"].isin(prev_short) & (grp <= exit_groups)
        lg = (grp == n) | keep_l
        sh = (grp == 1) | keep_s
        df.loc[g.index, "long"], df.loc[g.index, "short"] = lg, sh
        prev_long, prev_short = set(g.loc[lg, "permno"]), set(g.loc[sh, "permno"])
    return df


def leg_weights(df: pd.DataFrame, weighting: str = "value") -> pd.DataFrame:
    """Target weights w_{i,t} in each leg, each leg summing to one dollar.

    Requires boolean columns ``long`` and ``short``. Returns long format:
    permno, month, leg ('L' long, 'S' short), w, ret_next, spread.
    """
    out = []
    for leg, col in (("L", "long"), ("S", "short")):
        g = df[df[col]].copy()
        raw = g["me"].clip(lower=0) if weighting == "value" else pd.Series(1.0, index=g.index)
        g["w"] = raw / raw.groupby(g["month"]).transform("sum")
        g["leg"] = leg
        out.append(g[["permno", "month", "leg", "w", "ret_next", "spread"]])
    return pd.concat(out, ignore_index=True)


def portfolio_returns(w: pd.DataFrame) -> pd.DataFrame:
    """Gross return, one-way turnover, and spread cost per rebalancing month.

    Portfolio formed at end of month t earns ret_next over t+1.
    Pre-trade weight at t+1: w~_{i,t+1} = w_{i,t}(1 + R_{i,t+1}) / sum_j w_{j,t}(1 + R_{j,t+1}).
    TO_{t+1} = sum over legs and stocks of |w_{i,t+1} - w~_{i,t+1}| (exits have w = 0).
    TC_{t+1} = sum c_{i,t+1} |w_{i,t+1} - w~_{i,t+1}|, c = spread / 2; a missing spread
    is set to that month's median spread across traded stocks.
    The first formation month has no turnover (NaN).
    """
    w = w.copy()
    w["ret_next"] = w["ret_next"].fillna(0.0)
    gross = (w.assign(wr=w["w"] * w["ret_next"]).groupby(["month", "leg"])["wr"].sum()
              .unstack("leg"))
    res = pd.DataFrame({"r_long": gross["L"], "r_short": gross["S"]})
    res["gross"] = res["r_long"] - res["r_short"]

    months = sorted(w["month"].unique())
    to, tc = {months[0]: np.nan}, {months[0]: np.nan}
    by_m = {m: g for m, g in w.groupby("month")}
    for prev, cur in zip(months[:-1], months[1:]):
        a = by_m[prev]
        drift = a["w"] * (1 + a["ret_next"])
        a = a.assign(w_pre=drift / drift.groupby(a["leg"]).transform("sum"))
        b = by_m[cur]
        m = a[["permno", "leg", "w_pre", "spread"]].merge(
            b[["permno", "leg", "w", "spread"]], on=["permno", "leg"], how="outer",
            suffixes=("_old", ""))
        m[["w_pre", "w"]] = m[["w_pre", "w"]].fillna(0.0)
        m["spread"] = m["spread"].fillna(m["spread_old"])
        m["spread"] = m["spread"].fillna(m["spread"].median())
        dw = (m["w"] - m["w_pre"]).abs()
        to[cur] = float(dw.sum())
        tc[cur] = float((0.5 * m["spread"] * dw).sum())
    res["turnover"] = pd.Series(to)
    res["tc_spread"] = pd.Series(tc)
    return res


def performance(r: pd.Series, periods: int = 12) -> dict:
    r = r.dropna()
    wealth = (1 + r).cumprod()
    dd = wealth / wealth.cummax() - 1
    return {"mean_monthly": float(r.mean()), "sd_monthly": float(r.std(ddof=1)),
            "sharpe_ann": float(np.sqrt(periods) * r.mean() / r.std(ddof=1)),
            "max_drawdown": float(dd.min()), "n_months": len(r)}


def cost_table(res: pd.DataFrame, flat_bps: list[float], periods: int = 12) -> pd.DataFrame:
    """Gross, spread-cost net, and flat-cost net performance; break-even cost.

    net_flat_t(c) = gross_t - c * TO_t;  net_spread_t = gross_t - TC_t
    c* = sum_t gross_t / sum_t TO_t (over months with turnover).
    """
    ok = res["turnover"].notna()
    r = res[ok]
    rows = [{"scenario": "gross", **performance(r["gross"], periods)},
            {"scenario": "net_spread", **performance(r["gross"] - r["tc_spread"], periods)}]
    for c in flat_bps:
        rows.append({"scenario": f"net_flat_{c:g}bps",
                     **performance(r["gross"] - c / 1e4 * r["turnover"], periods)})
    out = pd.DataFrame(rows)
    out["avg_turnover"] = float(r["turnover"].mean())
    out["avg_tc_spread"] = float(r["tc_spread"].mean())
    tot_to = r["turnover"].sum()
    out["breakeven_bps"] = float(1e4 * r["gross"].sum() / tot_to) if tot_to > 0 else np.nan
    return out


def smooth_forecasts(df: pd.DataFrame, lam: float) -> pd.Series:
    """rbar_{i,t} = lam * yhat_{i,t} + (1 - lam) * rbar_{i,t-1}; starts at yhat when the
    previous month is missing for that stock."""
    df = df.sort_values(["permno", "month"])
    out = pd.Series(index=df.index, dtype=float)
    for _, g in df.groupby("permno", sort=False):
        prev_m, prev = None, None
        vals = []
        for m, y in zip(g["month"], g["yhat"]):
            v = y if (prev is None or m != prev_m + 1) else lam * y + (1 - lam) * prev
            vals.append(v)
            prev_m, prev = m, v
        out.loc[g.index] = vals
    return out


def nyse_size_filter(df: pd.DataFrame, pct: float) -> pd.Series:
    """True if ME at t is at or above the NYSE ``pct`` percentile in that month."""
    nyse = df["exchcd"].isin([1, 31])
    bp = df[nyse].groupby("month")["me"].quantile(pct)
    return df["me"] >= df["month"].map(bp)

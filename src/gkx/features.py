"""Signals (characteristics), preprocessing, regimes, and the analysis panel.

Timing: a row is indexed by feature month ``month`` = t. Its target ``exret`` is the
excess return of month t+1 (``ret_month``). Every input in the row is known at the
end of month t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.arrays import PeriodArray

from gkx import paths
from gkx.config import get_logger

log = get_logger("features")

ID_COLS = ["permno", "month", "ret_month"]
META_COLS = ["exret", "ret_next", "me", "exchcd", "spread", "sigma"]


# ---------------------------------------------------------------- characteristics
def load_gkx_characteristics(cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """Load the characteristic panel posted by the GKX authors, restricted to the sample.

    Per the file readme, the row dated month M holds already-lagged characteristics and
    pairs with the return of month M (``already_lagged: true``). Only rows that can map
    to a return month inside the sample window are read.
    """
    c = cfg["characteristics"]["gkx_file"]
    src = paths.resolve(c["path"])
    pq_path = src.with_suffix(".parquet")  # produced by scripts/00_csv_to_parquet.py
    s0, s1 = pd.Period(cfg["sample"]["start"], "M"), pd.Period(cfg["sample"]["end"], "M")
    if not c.get("already_lagged", True):   # rows dated t predict t+1
        s0, s1 = s0 - 1, s1 - 1
    lo, hi = s0.year * 10000 + s0.month * 100, s1.year * 10000 + s1.month * 100 + 31
    if pq_path.exists():
        import pyarrow.parquet as pq

        tbl = pq.read_table(pq_path, filters=[(c["date_col"], ">=", lo), (c["date_col"], "<=", hi)])
        df = tbl.to_pandas(self_destruct=True)
        del tbl
    else:
        df = pd.read_csv(src)
        df = df[(df[c["date_col"]] >= lo) & (df[c["date_col"]] <= hi)]
    d = df.pop(c["date_col"]).astype("int64")
    # months since 1970-01 -> Period[M] without going through strings
    ordinal = ((d // 10000) - 1970) * 12 + (d // 100 % 100) - 1
    df["month"] = PeriodArray(ordinal.to_numpy(dtype="int64"), dtype="period[M]")
    del d, ordinal
    df = df.rename(columns={c["id_col"]: "permno", c["sic2_col"]: "sic2"})
    drop = set(c["drop_cols"]) | {"month", "permno", "sic2"}
    char_cols = [col for col in df.columns if col not in drop]
    ids = {c["id_col"], c["date_col"], c["sic2_col"]}
    extra = [col for col in df.columns if col in set(c["drop_cols"]) - ids]
    if extra:
        df = df.drop(columns=extra)
    log.info("GKX characteristics in sample window: %d rows, %d characteristics",
             len(df), len(char_cols))
    if len(char_cols) != 94:
        log.warning("expected 94 characteristics, found %d: check drop_cols", len(char_cols))
    return df, char_cols


def rank_transform(df: pd.DataFrame, cols: list[str], lo: float = -1.0, hi: float = 1.0,
                   by: str = "month") -> pd.DataFrame:
    """Cross-sectional rank mapped to [lo, hi]; missing -> that month's median rank.

    Small-data convenience wrapper around :func:`rank_transform_array`.
    """
    out = df.reset_index(drop=True)
    X = np.array(out[cols].to_numpy(dtype="float32"), copy=True)
    keys = out[by].astype("int64").to_numpy() if not isinstance(out[by].dtype, pd.PeriodDtype) \
        else out[by].dt.to_timestamp().astype("int64").to_numpy()
    rank_transform_array(X, keys, lo, hi)
    out[cols] = X
    return out


def rank_transform_array(X: np.ndarray, keys: np.ndarray, lo: float = -1.0,
                         hi: float = 1.0) -> None:
    """In-place cross-sectional rank transform of a float32 matrix (any row order).

    Rows with equal ``keys`` form one cross-section. For each column within a
    cross-section: rank (average ties) among non-missing values,
    x = lo + (hi - lo) * (rank - 1) / (n - 1); missing values are set to the median
    of x in that cross-section; n == 1 maps to the midpoint; n == 0 sets the midpoint.
    Only one cross-section is materialized at a time.
    """
    from scipy.stats import rankdata

    mid = np.float32(0.5 * (lo + hi))
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    bounds = np.flatnonzero(np.diff(sk)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(sk)]])
    for a, b in zip(starts, ends):
        idx = order[a:b]
        blk = X[idx]
        valid = ~np.isnan(blk)
        n = valid.sum(axis=0)
        r = rankdata(blk, axis=0, nan_policy="omit").astype("float32")  # NaN stays NaN
        with np.errstate(invalid="ignore", divide="ignore"):
            x = lo + (hi - lo) * (r - 1) / np.where(n > 1, n - 1, np.nan).astype("float32")
        x[:, n == 1] = np.where(valid[:, n == 1], mid, np.nan)
        med = np.nanmedian(np.where(n > 0, x, mid), axis=0).astype("float32")
        med = np.where(np.isnan(med), mid, med)
        X[idx] = np.where(valid, x, med)


def industry_dummies(sic2: pd.Series, categories: list | None = None) -> pd.DataFrame:
    cats = sorted(sic2.dropna().unique()) if categories is None else categories
    s = pd.Categorical(sic2, categories=cats)
    d = pd.get_dummies(s, prefix="sic2", dtype="int8")
    d.index = sic2.index
    return d


# ---------------------------------------------------------------- GKX covariates
def gkx_covariates(C: np.ndarray, M: np.ndarray, D: np.ndarray | None = None) -> np.ndarray:
    """z_{i,t} = x_t (x) c_{i,t}, then the industry dummies (GKX eq. 21).

    C: (n, Pc) ranked characteristics; M: (n, Px) macro predictors of the row's month
    WITHOUT the constant; D: (n, 74) industry dummies or None.
    x_t = (1, M) so the first Pc columns are c itself; column block j (j = 0..Px) is
    x_{t,j} * c. With Pc = 94, Px = 8 and 74 dummies this gives 94 * 9 + 74 = 920.
    """
    n = C.shape[0]
    x = np.concatenate([np.ones((n, 1), dtype=np.float32), M.astype(np.float32)], axis=1)
    Z = (x[:, :, None] * C[:, None, :].astype(np.float32)).reshape(n, -1)
    return Z if D is None else np.concatenate([Z, D.astype(np.float32)], axis=1)


def gkx_covariate_names(char_cols: list[str], macro_cols: list[str],
                        dummy_cols: list[str]) -> list[str]:
    names = list(char_cols)
    for m in macro_cols:
        names += [f"{c}*{m}" for c in char_cols]
    return names + list(dummy_cols)


# ---------------------------------------------------------------- regimes
def regime_cutoff(sigma: pd.Series, test_year: int, history_start: str) -> float:
    """Median of sigma over feature months in [history_start, Dec(test_year - 1)]."""
    s = sigma.loc[pd.Period(history_start, "M"): pd.Period(f"{test_year - 1}-12", "M")]
    return float(s.dropna().median())


def label_high(sigma_values: pd.Series, cutoff: float) -> pd.Series:
    return (sigma_values > cutoff).astype("int8")


def volatility_training_weight(meta_train: pd.DataFrame, sigma: pd.Series, test_year: int,
                               history_start: str, alpha: float) -> np.ndarray:
    """E2 (proposal eq. 5-6): per-row training weight w_t(alpha).

    w_t(alpha) = (1 + alpha * High_t) / [sum_s N_s (1 + alpha * High_s) / sum_s N_s],
    where High_t uses the cutoff frozen before the test year (``regime_cutoff``) and is
    constant within a feature month, so summing (1 + alpha*High_row) over all training
    ROWS already equals sum_s N_s (1 + alpha*High_s) -- no explicit month grouping is
    needed. The weights average to 1 (weighted by month size); alpha = 0 gives every
    row weight 1 exactly, reproducing the unweighted baseline.

    ``meta_train`` must carry a ``sigma`` column (the row's feature-month market
    volatility, already in the panel) and is expected to hold only TRAINING rows of one
    fold; this function is never applied to validation or test rows.
    """
    cutoff = regime_cutoff(sigma, test_year, history_start)
    high = (meta_train["sigma"].to_numpy(dtype="float64") > cutoff).astype("float64")
    num = 1.0 + alpha * high
    s = num.sum()
    w = num * (len(num) / s) if s > 0 else np.ones_like(num)
    return w.astype("float32")


def attach_regimes(df: pd.DataFrame, sigma: pd.Series, cfg: dict,
                   col: str = "high") -> pd.DataFrame:
    """Add sigma_t and High_t to rows keyed by (month, ret_month).

    For a row whose return month is in year Y, High_t = 1{sigma_t > cutoff(Y)},
    where cutoff(Y) uses only feature months up to Dec(Y-1).
    """
    out = df.drop(columns=[c for c in ("sigma", col) if c in df.columns])
    out = out.merge(sigma.rename("sigma").reset_index(), on="month", how="left")
    years = out["ret_month"].dt.year
    hs = cfg["regime"]["history_start"]
    cut = {y: regime_cutoff(sigma, y, hs) for y in years.unique()}
    out["vol_cutoff"] = years.map(cut)
    out[col] = (out["sigma"] > out["vol_cutoff"]).astype("int8")
    return out


def add_vol_interactions(X: pd.DataFrame, sigma: pd.Series, char_cols: list[str],
                         mu: float, sd: float) -> pd.DataFrame:
    """E2 features: standardized sigma_t times each characteristic.

    mu and sd must come from pre-test data only (passed in by the caller).
    """
    z = ((sigma - mu) / sd).astype("float32").to_numpy()[:, None]
    inter = pd.DataFrame(X[char_cols].to_numpy() * z, index=X.index,
                         columns=[f"volx_{c}" for c in char_cols])
    return pd.concat([X, inter], axis=1)


# ---------------------------------------------------------------- panel
def build_panel(chars: pd.DataFrame, char_cols: list[str], returns: pd.DataFrame,
                sigma: pd.Series, spreads: pd.DataFrame | None, cfg: dict) -> pd.DataFrame:
    """Merge features known at the end of month t with the excess return of month t+1.

    returns: permno, month, exret, ret_total, me, exchcd (from data.add_excess_returns)
    Output columns ``month`` (= t) and ``ret_month`` (= t+1) always have this meaning,
    whichever convention the characteristic file uses. Memory: the wide characteristic
    matrix is handled as one float32 array and copied once; ``chars`` is emptied.
    """
    lo, hi = cfg["characteristics"]["rank_to"]
    s0, s1 = pd.Period(cfg["sample"]["start"], "M"), pd.Period(cfg["sample"]["end"], "M")
    lagged = cfg["characteristics"]["gkx_file"].get("already_lagged", True)

    meta = chars[["permno", "month", "sic2"]].copy()
    X = chars[char_cols].to_numpy(dtype="float32")
    chars.drop(columns=char_cols, inplace=True)  # release the caller's copy
    if lagged:
        # datashare.csv: row DATE = 1957-03 holds lagged characteristics that pair
        # with the March 1957 return (file readme). So DATE is the return month and
        # the feature month t is the month before it.
        meta["ret_month"] = meta["month"]
        meta["month"] = meta["month"] - 1
    else:
        meta["ret_month"] = meta["month"] + 1

    order = np.argsort(meta["month"].dt.to_timestamp().astype("int64").to_numpy(), kind="stable")
    meta = meta.iloc[order].reset_index(drop=True)
    X = X[order]
    keys = meta["month"].dt.to_timestamp().astype("int64").to_numpy()
    rank_transform_array(X, keys, lo, hi)
    log.info("rank transform done: %d rows", len(meta))

    meta["row"] = np.arange(len(meta))
    nxt = returns[["permno", "month", "exret", "ret_total"]].rename(
        columns={"month": "ret_month", "ret_total": "ret_next"})
    cur = returns[["permno", "month", "me", "exchcd"]]
    m = (meta.merge(nxt, on=["permno", "ret_month"], how="inner")
             .merge(cur, on=["permno", "month"], how="left"))
    n0 = len(m)
    m = m.dropna(subset=["exret"])
    log.info("dropped %d rows without a valid next-month return", n0 - len(m))
    m = m[(m["ret_month"] >= s0) & (m["ret_month"] <= s1)]
    m = m.merge(sigma.rename("sigma").reset_index(), on="month", how="left")
    if spreads is not None:
        m = m.merge(spreads, on=["permno", "month"], how="left")
    else:
        m["spread"] = np.nan
    m = m.sort_values(["month", "permno"]).reset_index(drop=True)

    X = X[m["row"].to_numpy()]
    dummies = industry_dummies(m["sic2"])
    panel = pd.concat([m.drop(columns=["row", "sic2"]),
                       pd.DataFrame(X, columns=char_cols), dummies], axis=1)
    del X, m, dummies
    log.info("panel: %d stock-months, %d return months, %d features",
             len(panel), panel["ret_month"].nunique(), len(feature_columns(panel)))
    return panel


def feature_columns(panel: pd.DataFrame) -> list[str]:
    skip = set(ID_COLS) | set(META_COLS)
    return [c for c in panel.columns if c not in skip]

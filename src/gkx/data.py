"""Download (WRDS), clean, and merge raw data.

Conventions
-----------
* ``month`` is a pandas monthly Period. CRSP dates (last trading day) are mapped to it.
* Returns are decimals. Market equity ``me`` is in $ millions.
* Raw downloads are written to data/raw/ once and never edited.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gkx import paths
from gkx.config import get_logger

log = get_logger("data")


# ---------------------------------------------------------------- WRDS download
def connect(cfg: dict):
    import wrds  # imported lazily so tests run without the wrds package configured

    return wrds.Connection(wrds_username=cfg["wrds"]["username"])


def _months_back(month: str, n: int) -> str:
    return str(pd.Period(month, "M") - n)


def download_crsp_monthly(db, cfg: dict) -> pd.DataFrame:
    t = cfg["wrds"]["tables"]
    # one extra month before the first return month: features at t predict t+1
    start = pd.Period(_months_back(cfg["sample"]["start"], 1), "M").start_time.date()
    end = pd.Period(cfg["sample"]["end"], "M").end_time.date()
    sql = f"""
        SELECT a.permno, a.date, a.ret, a.retx, a.prc, a.shrout, a.vol,
               b.shrcd, b.exchcd, b.siccd
        FROM {t['msf']} AS a
        JOIN {t['msenames']} AS b
          ON a.permno = b.permno AND a.date BETWEEN b.namedt AND b.nameendt
        WHERE a.date BETWEEN '{start}' AND '{end}'
    """
    return db.raw_sql(sql, date_cols=["date"])


def download_delistings(db, cfg: dict) -> pd.DataFrame:
    t = cfg["wrds"]["tables"]
    sql = f"SELECT permno, dlstdt, dlret, dlstcd FROM {t['msedelist']}"
    return db.raw_sql(sql, date_cols=["dlstdt"])


def download_market(db, cfg: dict) -> pd.DataFrame:
    """CRSP value-weighted market return; starts early enough for the vol window."""
    t = cfg["wrds"]["tables"]
    start = pd.Period(_months_back(cfg["sample"]["start"], 36), "M").start_time.date()
    end = pd.Period(cfg["sample"]["end"], "M").end_time.date()
    sql = f"SELECT date, vwretd FROM {t['msi']} WHERE date BETWEEN '{start}' AND '{end}'"
    return db.raw_sql(sql, date_cols=["date"])


def download_riskfree(db, cfg: dict) -> pd.DataFrame:
    t = cfg["wrds"]["tables"]
    return db.raw_sql(f"SELECT date, rf FROM {t['ff_monthly']}", date_cols=["date"])


def download_crsp_daily(db, cfg: dict, year: int) -> pd.DataFrame:
    """Daily close/high/low for the Abdi-Ranaldo spread estimator (one year per call)."""
    t = cfg["wrds"]["tables"]
    sql = f"""
        SELECT permno, date, prc, askhi, bidlo
        FROM {t['dsf']}
        WHERE date BETWEEN '{year}-01-01' AND '{year}-12-31'
    """
    return db.raw_sql(sql, date_cols=["date"])


# ---------------------------------------------------------------- WRDS web-query output
def load_web_query(path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the WRDS web-query CRSP Monthly Stock extract into msf, delist, msi frames.

    The web form returns one row per stock-month with PERMNO, date, SHRCD, EXCHCD,
    SICCD, DLSTCD, DLRET, PRC, VOL, RET, SHROUT, RETX, vwretd. Letter codes in RET
    (e.g. 'C' = no valid previous price, 'B' = off exchange) become missing.
    """
    df = pd.read_csv(paths.resolve(path), low_memory=False)
    df.columns = [c.lower() for c in df.columns]
    for c in ("ret", "retx", "dlret"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.to_datetime(df["date"])
    msf = df[["permno", "date", "ret", "retx", "prc", "shrout", "vol", "shrcd", "exchcd",
              "siccd"]].copy()
    dl = df.loc[df["dlstcd"].notna(), ["permno", "date", "dlret", "dlstcd"]].rename(
        columns={"date": "dlstdt"})
    msi = df[["date", "vwretd"]].dropna().drop_duplicates("date").sort_values("date")
    log.info("web query: %d rows, %d permnos, %d delisting rows, %d market months",
             len(msf), msf["permno"].nunique(), len(dl), len(msi))
    return msf, dl, msi


# ---------------------------------------------------------------- macro predictors
# prefixed: "bm" and "ep" are also names of firm characteristics in datashare
MACRO_COLS = ["macro_" + c for c in ["dp", "ep", "bm", "ntis", "tbl", "tms", "dfy", "svar"]]


def load_goyal_macro(path) -> pd.DataFrame:
    """Eight Welch-Goyal (2008) predictors used by GKX (Sec. 2.1), one row per month.

    From Amit Goyal's monthly file (columns price, d12, e12, b/m, tbl, AAA, BAA, lty,
    ntis, svar):
      dp = log(d12) - log(price);  ep = log(e12) - log(price);  bm = b/m
      ntis = ntis;  tbl = tbl;  tms = lty - tbl;  dfy = BAA - AAA;  svar = svar
    Values are as of the end of ``month``. GKX do not standardize them. Output columns
    carry a ``macro_`` prefix (MACRO_COLS).
    """
    g = pd.read_csv(paths.resolve(path))
    g["month"] = pd.PeriodIndex(pd.to_datetime(g["yyyymm"].astype(str), format="%Y%m"),
                                freq="M")
    out = pd.DataFrame({
        "month": g["month"],
        "dp": np.log(g["d12"]) - np.log(g["price"]),
        "ep": np.log(g["e12"]) - np.log(g["price"]),
        "bm": g["b/m"],
        "ntis": g["ntis"],
        "tbl": g["tbl"],
        "tms": g["lty"] - g["tbl"],
        "dfy": g["BAA"] - g["AAA"],
        "svar": g["svar"],
    })
    return out.rename(columns={c: "macro_" + c for c in out.columns if c != "month"})


# ---------------------------------------------------------------- cleaning
def to_month(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.to_period("M")


def build_monthly_returns(msf: pd.DataFrame, delist: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Combine RET and DLRET; compute market equity; apply universe filters.

    R_total = (1 + RET)(1 + DLRET) - 1 when both exist; the available one otherwise.
    A delisting month with missing DLRET is flagged, never filled with zero, unless
    ``returns.missing_dlret == "shumway"`` (then -30% for performance delistings).
    """
    df = msf.copy()
    df["month"] = to_month(df["date"])
    s = cfg["sample"]
    df = df[df["exchcd"].isin(s["exchcd"])]
    if s["shrcd"] is not None:
        df = df[df["shrcd"].isin(s["shrcd"])]
    # msenames can overlap at name-change boundaries: keep one row per permno-month
    df = df.sort_values(["permno", "month", "date"])
    df = df.drop_duplicates(["permno", "month"], keep="last")

    dl = delist.dropna(subset=["dlstdt"]).copy()
    dl["month"] = to_month(dl["dlstdt"])
    dl = dl[["permno", "month", "dlret", "dlstcd"]].drop_duplicates(["permno", "month"])
    df = df.merge(dl, on=["permno", "month"], how="left")

    delisted = df["dlstcd"].notna() & (df["dlstcd"] != 100)  # 100 = still active
    missing_dl = delisted & df["dlret"].isna()
    if cfg["returns"]["missing_dlret"] == "shumway":
        perf = missing_dl & df["dlstcd"].isin(cfg["returns"]["shumway_codes"])
        df.loc[perf, "dlret"] = cfg["returns"]["shumway_value"]
    df["dlret_missing"] = missing_dl

    ret, dlret = df["ret"], df["dlret"]
    df["ret_total"] = np.where(
        ret.notna() & dlret.notna(), (1 + ret) * (1 + dlret) - 1,
        np.where(ret.notna(), ret, dlret),
    )
    df["prc"] = df["prc"].abs()  # negative = bid/ask midpoint
    df["me"] = df["prc"] * df["shrout"] / 1e3  # shrout in thousands -> $ millions
    if s["min_price"] is not None:
        df = df[df["prc"] >= s["min_price"]]

    log.info("monthly returns: %d rows, %d permnos; delisting months with missing DLRET: %d",
             len(df), df["permno"].nunique(), int(missing_dl.sum()))
    return df[["permno", "month", "ret_total", "me", "exchcd", "shrcd", "siccd",
               "dlret_missing"]]


def add_excess_returns(ret: pd.DataFrame, rf: pd.DataFrame) -> pd.DataFrame:
    rf = rf.rename(columns={"dateff": "date"}).copy()
    rf["month"] = to_month(rf["date"])
    # FF factors on WRDS are decimals; guard against percent units
    if rf["rf"].abs().median() > 0.05:
        rf["rf"] = rf["rf"] / 100
    out = ret.merge(rf[["month", "rf"]], on="month", how="left")
    if out["rf"].isna().any():
        raise ValueError("risk-free rate missing for some months")
    out["exret"] = out["ret_total"] - out["rf"]
    return out


def market_volatility(msi: pd.DataFrame, window: int = 12, annualize: bool = True) -> pd.Series:
    """sigma_t = sqrt(12) * sd(R^M_{t-window+1}, ..., R^M_t), sample sd (ddof=1).

    Uses only months up to and including t. Indexed by monthly Period.
    """
    m = msi.copy()
    m["month"] = to_month(m["date"])
    r = m.set_index("month")["vwretd"].sort_index()
    sigma = r.rolling(window, min_periods=window).std(ddof=1)
    if annualize:
        sigma = sigma * np.sqrt(12)
    return sigma.rename("sigma")


# ---------------------------------------------------------------- spreads
def abdi_ranaldo_monthly(daily: pd.DataFrame, variant: str = "monthly") -> pd.DataFrame:
    """Abdi and Ranaldo (2017) effective spread from daily close, high, low.

    eta_t = (log H_t + log L_t) / 2,  c_t = log close_t
    two-day moment  m_t = 4 (c_t - eta_t)(c_t - eta_{t+1})
    variant "monthly":           S = sqrt(max(mean_t m_t, 0))
    variant "two_day_corrected": S = mean_t sqrt(max(m_t, 0))
    Both days of a pair must be in the same month. Returns proportional spread S.
    """
    d = daily.copy()
    d["close"] = d["prc"].abs()
    valid = (d["askhi"] > 0) & (d["bidlo"] > 0) & (d["close"] > 0) & (d["askhi"] >= d["bidlo"])
    d = d[valid].sort_values(["permno", "date"])
    d["month"] = to_month(d["date"])
    d["c"] = np.log(d["close"])
    d["eta"] = 0.5 * (np.log(d["askhi"]) + np.log(d["bidlo"]))
    g = d.groupby(["permno", "month"], sort=False)
    d["eta_next"] = g["eta"].shift(-1)
    d["m"] = 4 * (d["c"] - d["eta"]) * (d["c"] - d["eta_next"])
    d = d.dropna(subset=["m"])
    if variant == "monthly":
        s = d.groupby(["permno", "month"])["m"].mean().clip(lower=0) ** 0.5
    elif variant == "two_day_corrected":
        s = (d["m"].clip(lower=0) ** 0.5).groupby([d["permno"], d["month"]]).mean()
    else:
        raise ValueError(variant)
    return s.rename("spread").reset_index()


# ---------------------------------------------------------------- io helpers
def write_parquet_chunked(path, meta: pd.DataFrame, X: np.ndarray, x_cols: list[str],
                          extra: pd.DataFrame | None = None, rows_per_group: int = 250_000):
    """Write [meta | X | extra] row-aligned to parquet without building one big DataFrame.

    meta/extra are DataFrames (Period columns are converted to month-end timestamps);
    X is a float32 matrix whose columns are named by x_cols.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = paths.resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def prep(df):
        out = df.reset_index(drop=True)
        for c in out.columns:
            if isinstance(out[c].dtype, pd.PeriodDtype):
                out[c] = out[c].dt.to_timestamp(how="end").dt.normalize()
        return out

    meta = prep(meta)
    extra = prep(extra) if extra is not None else None
    n = len(meta)
    assert X.shape[0] == n and (extra is None or len(extra) == n)
    writer = None
    for i in range(0, n, rows_per_group):
        j = min(i + rows_per_group, n)
        cols = {c: pa.array(meta[c].iloc[i:j]) for c in meta.columns}
        for k, c in enumerate(x_cols):
            cols[c] = pa.array(np.ascontiguousarray(X[i:j, k]))
        if extra is not None:
            for c in extra.columns:
                cols[c] = pa.array(extra[c].iloc[i:j])
        t = pa.table(cols)
        if writer is None:
            writer = pq.ParquetWriter(path, t.schema, compression="zstd")
        writer.write_table(t)
    writer.close()


def read_matrix(path, x_cols: list[str], rows: np.ndarray | None = None) -> np.ndarray:
    """Read columns x_cols of a parquet file into one float32 matrix, column by column,
    optionally taking only ``rows`` (integer positions)."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(paths.resolve(path), columns=x_cols)
    n = len(tbl) if rows is None else len(rows)
    X = np.empty((n, len(x_cols)), dtype="float32")
    for k, c in enumerate(x_cols):
        col = tbl.column(c).to_numpy()
        X[:, k] = col if rows is None else col[rows]
    return X



def save(df: pd.DataFrame, path) -> None:
    path = paths.resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for c in out.columns:  # parquet has no Period type
        if isinstance(out[c].dtype, pd.PeriodDtype):
            out[c] = out[c].dt.to_timestamp(how="end").dt.normalize()
    out.to_parquet(path, index=False)


def load(path, period_cols=("month",)) -> pd.DataFrame:
    df = pd.read_parquet(paths.resolve(path))
    for c in period_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c]).dt.to_period("M")
    return df

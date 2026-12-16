"""Build the analysis panel: data/processed/panel.parquet and sigma_{12,6}m.parquet.

Three stages, each run in its own process so peak memory stays low (the container
has ~6 GB usable):
  returns : delisting-adjusted excess returns, market volatility, spreads
  rank    : ranked characteristics -> data/interim/chars_ranked.parquet
  panel   : merge features(t) with the target(t+1), industry dummies -> panel.parquet
`python scripts/02_build_dataset.py` runs all three; `--stage X` runs one.
"""

import argparse
import subprocess
import sys

import numpy as np
import pandas as pd
from pandas.arrays import PeriodArray

from gkx import data, features, paths
from gkx.config import get_logger, load_config

log = get_logger("02_build_dataset")
STAGES = ["returns", "rank", "panel"]


def stage_returns(cfg):
    web = paths.RAW / "crsp_msf_web.csv.gz"
    if web.exists():  # WRDS web-query extract (one file)
        msf, delist, msi = data.load_web_query(web)
        rf = pd.read_csv(paths.RAW / "ff_monthly.csv")
    else:  # wrds-library downloads from 01_get_data.py
        msf = pd.read_parquet(paths.RAW / "crsp_msf.parquet")
        delist = pd.read_parquet(paths.RAW / "crsp_msedelist.parquet")
        msi = pd.read_parquet(paths.RAW / "crsp_msi.parquet")
        rf = pd.read_parquet(paths.RAW / "ff_monthly.parquet")

    ret = data.build_monthly_returns(msf, delist, cfg)
    ret = data.add_excess_returns(ret, rf)
    data.save(ret, paths.INTERIM / "returns.parquet")

    r = cfg["regime"]
    for w in sorted({r["window_months"], 6}):  # main window and the 6-month robustness
        s = data.market_volatility(msi, w, r["annualize"])
        data.save(s.reset_index(), paths.PROCESSED / f"sigma_{w}m.parquet")

    daily_dir = paths.RAW / "crsp_dsf"
    if daily_dir.exists():
        parts = []
        for f in sorted(daily_dir.glob("dsf_*.parquet")):
            parts.append(data.abdi_ranaldo_monthly(pd.read_parquet(f),
                                                   cfg["portfolio"]["spread_variant"]))
            log.info("spreads from %s", f.name)
        data.save(pd.concat(parts, ignore_index=True), paths.INTERIM / "spreads.parquet")
    else:
        log.warning("no daily data: spread-based costs will be unavailable")


def stage_rank(cfg):
    import pyarrow.parquet as pq

    if cfg["characteristics"]["source"] != "gkx_file":
        raise NotImplementedError("self-built characteristics are not implemented yet")
    c = cfg["characteristics"]["gkx_file"]
    lo, hi = cfg["characteristics"]["rank_to"]
    lagged = c.get("already_lagged", True)
    s0, s1 = pd.Period(cfg["sample"]["start"], "M"), pd.Period(cfg["sample"]["end"], "M")
    if not lagged:  # rows dated t predict t+1
        s0, s1 = s0 - 1, s1 - 1
    d_lo, d_hi = s0.year * 10000 + s0.month * 100, s1.year * 10000 + s1.month * 100 + 31

    src = paths.resolve(c["path"]).with_suffix(".parquet")
    tbl = pq.read_table(src, filters=[(c["date_col"], ">=", d_lo), (c["date_col"], "<=", d_hi)])
    ids = {c["id_col"], c["date_col"], c["sic2_col"]} | set(c["drop_cols"])
    char_cols = [col for col in tbl.column_names if col not in ids]
    if len(char_cols) != 94:
        log.warning("expected 94 characteristics, found %d: check drop_cols", len(char_cols))
    n = len(tbl)
    X = np.empty((n, len(char_cols)), dtype="float32")
    for k, col in enumerate(char_cols):
        X[:, k] = tbl.column(col).to_numpy()
    d = tbl.column(c["date_col"]).to_numpy().astype("int64")
    meta = pd.DataFrame({"permno": tbl.column(c["id_col"]).to_numpy().astype("int32"),
                         "sic2": tbl.column(c["sic2_col"]).to_numpy().astype("float32")})
    del tbl
    log.info("GKX characteristics in sample window: %d rows, %d characteristics", n, len(char_cols))

    ordinal = ((d // 10000) - 1970) * 12 + (d // 100 % 100) - 1  # months since 1970-01
    file_month = pd.Series(PeriodArray(ordinal, dtype="period[M]"))
    if lagged:  # row dated M pairs with the return of month M (file readme)
        meta["ret_month"], meta["month"] = file_month, file_month - 1
    else:
        meta["ret_month"], meta["month"] = file_month + 1, file_month
    features.rank_transform_array(X, ordinal, lo, hi)
    log.info("rank transform done")

    data.write_parquet_chunked(paths.INTERIM / "chars_ranked.parquet",
                               meta[["permno", "month", "ret_month", "sic2"]], X, char_cols)
    pd.Series(char_cols, name="characteristic").to_csv(paths.PROCESSED / "char_cols.csv",
                                                        index=False)


def stage_panel(cfg):
    import pyarrow.parquet as pq

    char_cols = pd.read_csv(paths.PROCESSED / "char_cols.csv")["characteristic"].tolist()
    src = paths.INTERIM / "chars_ranked.parquet"
    meta = pq.read_table(src, columns=["permno", "month", "ret_month", "sic2"]).to_pandas()
    for col in ("month", "ret_month"):
        meta[col] = pd.to_datetime(meta[col]).dt.to_period("M")
    meta["row"] = np.arange(len(meta))

    returns = data.load(paths.INTERIM / "returns.parquet")
    sigma = data.load(paths.PROCESSED / f"sigma_{cfg['regime']['window_months']}m.parquet")
    sigma = sigma.set_index("month")["sigma"]
    spreads = None
    if (paths.INTERIM / "spreads.parquet").exists():
        spreads = data.load(paths.INTERIM / "spreads.parquet")

    s0, s1 = pd.Period(cfg["sample"]["start"], "M"), pd.Period(cfg["sample"]["end"], "M")
    nxt = returns[["permno", "month", "exret", "ret_total"]].rename(
        columns={"month": "ret_month", "ret_total": "ret_next"})
    cur = returns[["permno", "month", "me", "exchcd"]]
    m = (meta.merge(nxt, on=["permno", "ret_month"], how="inner")
             .merge(cur, on=["permno", "month"], how="left"))
    del meta, returns
    n0 = len(m)
    m = m.dropna(subset=["exret"])
    log.info("dropped %d rows without a valid next-month return", n0 - len(m))
    m = m[(m["ret_month"] >= s0) & (m["ret_month"] <= s1)]
    m = m.merge(sigma.rename("sigma").reset_index(), on="month", how="left")
    macro = data.load_goyal_macro(paths.RAW / "goyal_monthly.csv")
    m = m.merge(macro, on="month", how="left")  # x_t observed at the end of month t
    if m[data.MACRO_COLS].isna().any().any():
        raise ValueError("macro predictors missing for some feature months")
    if spreads is not None:
        m = m.merge(spreads, on=["permno", "month"], how="left")
    else:
        m["spread"] = np.nan
    m = m.sort_values(["month", "permno"]).reset_index(drop=True)

    X = data.read_matrix(src, char_cols, rows=m["row"].to_numpy())
    dummies = features.industry_dummies(m["sic2"])
    meta_out = m.drop(columns=["row", "sic2"])
    n_feat = len(char_cols) + dummies.shape[1]
    log.info("panel: %d stock-months, %d return months, %d features",
             len(m), m["ret_month"].nunique(), n_feat)
    data.write_parquet_chunked(paths.PROCESSED / "panel.parquet", meta_out, X, char_cols,
                               extra=dummies)

    audit = m.groupby("ret_month").agg(
        n_stocks=("permno", "size"), spread_coverage=("spread", lambda s: s.notna().mean()),
        mean_exret=("exret", "mean"))
    audit.to_csv(paths.LOGS / "panel_audit_by_month.csv")
    log.info("done: %d stock-months, %d months", len(m), len(audit))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--stage", choices=STAGES)
    args = ap.parse_args()
    if args.stage is None:  # run every stage in a fresh interpreter
        for st in STAGES:
            log.info("=== stage %s ===", st)
            subprocess.run([sys.executable, __file__, "--config", args.config, "--stage", st],
                           check=True)
        return
    cfg = load_config(args.config)
    paths.ensure_dirs()
    {"returns": stage_returns, "rank": stage_rank, "panel": stage_panel}[args.stage](cfg)


if __name__ == "__main__":
    main()

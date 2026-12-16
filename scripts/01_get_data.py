"""Download raw data from WRDS into data/raw/ (never edited afterwards).

Run once:  python scripts/01_get_data.py
Already-downloaded files are skipped unless --force is given.
The GKX characteristic file must be placed at the path in config.yaml by hand.
"""

import argparse

from gkx import data, paths
from gkx.config import get_logger, load_config

log = get_logger("01_get_data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-daily", action="store_true", help="skip daily CRSP (spreads)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    paths.ensure_dirs()
    db = data.connect(cfg)

    jobs = {
        "crsp_msf.parquet": lambda: data.download_crsp_monthly(db, cfg),
        "crsp_msedelist.parquet": lambda: data.download_delistings(db, cfg),
        "crsp_msi.parquet": lambda: data.download_market(db, cfg),
        "ff_monthly.parquet": lambda: data.download_riskfree(db, cfg),
    }
    for fname, job in jobs.items():
        out = paths.RAW / fname
        if out.exists() and not args.force:
            log.info("skip %s (exists)", fname)
            continue
        df = job()
        df.to_parquet(out, index=False)
        log.info("saved %s: %d rows", fname, len(df))

    if not args.skip_daily:
        y0 = cfg["portfolio"]["daily_start_year"]
        y1 = int(cfg["sample"]["end"][:4])
        (paths.RAW / "crsp_dsf").mkdir(exist_ok=True)
        for y in range(y0, y1 + 1):
            out = paths.RAW / "crsp_dsf" / f"dsf_{y}.parquet"
            if out.exists() and not args.force:
                continue
            df = data.download_crsp_daily(db, cfg, y)
            df.to_parquet(out, index=False)
            log.info("saved daily %d: %d rows", y, len(df))

    chars = paths.resolve(cfg["characteristics"]["gkx_file"]["path"])
    if not chars.exists():
        log.warning("characteristic file not found at %s: download it from the GKX authors' "
                    "data page and place it there before step 02", chars)
    db.close()


if __name__ == "__main__":
    main()

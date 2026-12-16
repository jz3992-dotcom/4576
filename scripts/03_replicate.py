"""Replication: Elastic Net, GBRT, NN1 with annual refits over 1987-2016.

Outputs (results/replication/tables): table1_r2_oos, diebold_mariano_vs_enet,
decile_spread_performance, tuning_log; predictions in results/predictions/.
Quick check:  python scripts/03_replicate.py --models enet --max-years 2
"""

import argparse

from gkx import models, paths, pipeline, plotting
from gkx.config import get_logger, load_config

log = get_logger("03_replicate")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--models", nargs="+", default=["enet", "gbrt", "nn"])
    ap.add_argument("--max-years", type=int, default=None, help="debug: first N test years")
    args = ap.parse_args()
    cfg = load_config(args.config)

    meta, design, char_cols, sig = pipeline.load_inputs(cfg)
    splits = models.yearly_splits(cfg)[: args.max_years]
    preds, _ = pipeline.replicate(meta, design, cfg, args.models, splits)

    w = cfg["regime"]["window_months"]
    from gkx import features
    reg = features.attach_regimes(preds.drop_duplicates("month")[["month", "ret_month"]],
                                  sig[w], cfg)
    plotting.volatility_regimes(sig[w], reg, paths.REPL_FIGURES / "volatility_regimes.png")
    log.info("replication done")


if __name__ == "__main__":
    main()

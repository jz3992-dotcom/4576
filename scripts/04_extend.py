"""Extensions E1-E3 (proposal numbering) and the 6-month regime robustness check.

Requires step 03 (reads its saved predictions).
E1 (feature interactions, proposal eq. 4): accuracy, loss regression, portfolios by
    volatility regime, PLUS sigma-interacted model refits (``e2_models`` in this
    codebase's naming -- see config.yaml's ``extension`` comments for the mapping).
E2 (volatility-weighted training, proposal eq. 5-6): ``e2_weighted`` refits every model
    with the alpha-weighted loss and compares against the unweighted baseline.
E3 (turnover-penalized optimization, proposal eq. 7-8): ``e3_optimize`` replaces the
    decile rule with a per-month LP, in addition to the existing cost/heuristic
    comparison (``e3_costs``: flat/spread costs, liquid universe, buffer/smoothing).
"""

import argparse

from gkx import data, models, paths, pipeline
from gkx.config import get_logger, load_config

log = get_logger("04_extend")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--models", nargs="+", default=["enet", "gbrt", "nn"])
    ap.add_argument("--max-years", type=int, default=None)
    ap.add_argument("--skip", nargs="*", default=[],
                    choices=["e1", "e2", "e2w", "e3", "e3opt", "robust"])
    args = ap.parse_args()
    cfg = load_config(args.config)

    meta, design, char_cols, sig = pipeline.load_inputs(cfg)
    w = cfg["regime"]["window_months"]
    pp = ("month", "ret_month")
    preds = data.load(paths.PREDICTIONS / "baseline_test.parquet", period_cols=pp)
    val_preds = data.load(paths.PREDICTIONS / "baseline_val.parquet", period_cols=pp)
    preds = preds[preds["model"].isin(args.models)]

    if "e1" not in args.skip:
        pipeline.e1_regimes(preds, sig[w], cfg, label=f"{w}m")
    if "robust" not in args.skip:
        pipeline.e1_regimes(preds, sig[6], cfg, label="6m")
    if "e2" not in args.skip:
        splits = models.yearly_splits(cfg)[: args.max_years]
        e2 = pipeline.e2_models(meta, design, sig[w], cfg, args.models, splits)
        pipeline.e2_summary(preds, e2, sig[w], cfg)
    if "e2w" not in args.skip:
        splits = models.yearly_splits(cfg)[: args.max_years]
        e2w = pipeline.e2_weighted(meta, design, sig[w], cfg, args.models, splits)
        pipeline.e2_weighted_summary(preds, e2w, sig[w], cfg)
    if "e3" not in args.skip:
        pipeline.e3_costs(preds, val_preds, sig[w], cfg)
    if "e3opt" not in args.skip:
        pipeline.e3_optimize(preds, val_preds, sig[w], cfg)
    log.info("extensions done")


if __name__ == "__main__":
    main()

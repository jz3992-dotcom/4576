"""Diagnose GBRT+H's negative R^2_OOS: isolate each documented candidate cause on
ONE real test year (1987 by default), which is tractable on a laptop in minutes,
unlike the full 30-year run (README: ~2.9h on a 32-core machine for this model
alone). Run this AFTER `make dataset` (data/processed/panel.parquet must exist).

What this checks, each in isolation against the others held fixed:
  1. objective: "exact_huber" (the paper's Huber gradient exactly, models.py's
     new default) vs "lightgbm_builtin" (the original LightGBM objective="huber").
     docs/reproduction_audit/ records that these are PROVEN mathematically
     equivalent under LightGBM's default lambda_l2=0 (see
     test_gbrt_objective_variants_are_equivalent_under_default_regularization in
     tests/test_units.py) -- included here only so you can see that confirmed on
     real data too, not because it is still an open hypothesis.
  2. max_bin: LightGBM's histogram approximation (255, the current default) vs a
     much finer 1023-bin histogram, as a partial proxy for "how close to an exact
     split search would the result be" (a truly exact split search, as in
     GKX Algorithm 2, is not reachable with LightGBM; see note 4 below).
  3. max_trees / the validation-selected tree count: prints the chosen tree count
     and validation MSE curve for each (depth, learning rate) grid point, since
     the professor's feedback also asks to check tree count -- a very small
     best_trees (heavy early stopping) concentrated at one grid point can itself
     explain a weak or negative fit without any "bug" being present.
  4. sklearn cross-check: scikit-learn's GradientBoostingRegressor(loss="huber")
     does an EXACT split search (no histogram binning), giving a real, if
     imperfect, cross-check of the "histogram approximation" hypothesis. Caveat,
     stated once here rather than repeated: sklearn's Huber alpha is re-estimated
     from the CURRENT residuals every boosting iteration (a quantile PROPORTION),
     not fixed once from the training sample as GKX Table A.5 and our ``xi``
     specify, so this is a useful directional check, not an identical model.

Usage:
    python scripts/ablate_gbrt.py                  # test year 1987 (default)
    python scripts/ablate_gbrt.py --test-year 2008  # a different single year
"""

import argparse
import time

import numpy as np

from gkx import evaluation as ev
from gkx import models, pipeline
from gkx.config import get_logger, load_config

log = get_logger("ablate_gbrt")


def _single_fold(meta, design, cfg, test_year):
    sp = [s for s in models.yearly_splits(cfg) if s.test_year == test_year]
    if not sp:
        raise SystemExit(f"test_year {test_year} is not in configs/config.yaml's test range")
    sp = sp[0]
    idx = {name: np.flatnonzero(models.in_window(meta["ret_month"], win).to_numpy())
           for name, win in (("train", sp.train), ("val", sp.val), ("test", sp.test))}
    d = {k: design.take(r) for k, r in idx.items()}
    y = {k: meta.iloc[r]["exret"].to_numpy(dtype="float32") for k, r in idx.items()}
    return d, y


def _report(label, yhat, yte, g, t0):
    r2 = 100 * ev.r2_oos(yte, yhat)
    print(f"{label:46s} R2_oos = {r2:+.4f}%   {g}   ({time.time() - t0:.0f}s)")
    return r2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--test-year", type=int, default=1987)
    args = ap.parse_args()
    cfg = load_config(args.config)

    print(f"Loading inputs and building the {args.test_year} fold ...")
    meta, design, char_cols, _ = pipeline.load_inputs(cfg)
    d, y = _single_fold(meta, design, cfg, args.test_year)
    print(f"  train={len(y['train']):,}  val={len(y['val']):,}  test={len(y['test']):,}")

    gbrt_cfg = cfg["models"]["gbrt"]
    base = {"models": {"huber_quantile": cfg["models"]["huber_quantile"],
                       "gbrt": {**gbrt_cfg}},
           "compute": cfg.get("compute", {})}

    print("\n--- 1. objective variant (expected: identical, by proof) ---")
    for variant in ("exact_huber", "lightgbm_builtin"):
        c = {**base, "models": {**base["models"],
             "gbrt": {**base["models"]["gbrt"], "objective": variant}}}
        t0 = time.time()
        yhat, g, _ = models.gbrt(d["train"], y["train"], d["val"], y["val"], d["test"], c,
                                 seed=cfg["seed"] + args.test_year)
        _report(f"  {variant}", yhat, y["test"], g, t0)

    print("\n--- 2. max_bin (histogram resolution) ---")
    orig_dataset = models._lgb_dataset
    for max_bin in (255, 1023):
        def patched(d_, y_, reference=None, batch=100_000, _mb=max_bin):
            ds = orig_dataset(d_, y_, reference=reference, batch=batch)
            ds.params["max_bin"] = _mb
            return ds
        models._lgb_dataset = patched
        t0 = time.time()
        yhat, g, _ = models.gbrt(d["train"], y["train"], d["val"], y["val"], d["test"], base,
                                 seed=cfg["seed"] + args.test_year)
        _report(f"  max_bin={max_bin}", yhat, y["test"], g, t0)
    models._lgb_dataset = orig_dataset

    print("\n--- 3. tuning table (tree count / val MSE per grid point) ---")
    t0 = time.time()
    yhat, g, tab = models.gbrt(d["train"], y["train"], d["val"], y["val"], d["test"], base,
                               seed=cfg["seed"] + args.test_year)
    _report("  default config", yhat, y["test"], g, t0)
    print(tab.to_string(index=False))

    print("\n--- 4. sklearn GradientBoostingRegressor cross-check (exact split search) ---")
    print("  (caveat: sklearn's Huber alpha is a re-estimated quantile PROPORTION per "
          "iteration, not GKX's fixed xi -- directional check only, not identical)")
    from sklearn.ensemble import GradientBoostingRegressor

    Xtr, Xva, Xte = d["train"].features(), d["val"].features(), d["test"].features()
    for depth, lr in [(1, 0.1), (2, 0.1)]:
        t0 = time.time()
        best_mse, best_n = np.inf, None
        # sklearn scores on val via staged_predict rather than every n_estimators refit.
        # alpha IS the quantile level directly in sklearn's convention (e.g. 0.999), same
        # as GKX's huber_quantile -- not 1 minus it.
        m = GradientBoostingRegressor(loss="huber", alpha=cfg["models"]["huber_quantile"],
                                      max_depth=depth, learning_rate=lr,
                                      n_estimators=min(gbrt_cfg["max_trees"], 300),
                                      random_state=cfg["seed"] + args.test_year)
        m.fit(Xtr, y["train"])
        for i, pred in enumerate(m.staged_predict(Xva), start=1):
            mse = float(np.mean((y["val"] - pred) ** 2))
            if mse < best_mse:
                best_mse, best_n = mse, i
        yhat = next(p for i, p in enumerate(m.staged_predict(Xte), start=1) if i == best_n)
        r2 = 100 * ev.r2_oos(y["test"], yhat)
        print(f"  sklearn depth={depth} lr={lr} n_trees={best_n:<4d} "
              f"R2_oos = {r2:+.4f}%   ({time.time() - t0:.0f}s)")

    print("\nDone. Compare the four sections above: if (2) or (4) move R2_oos "
          "noticeably toward positive while (1) does not, that narrows the cause to "
          "the histogram approximation; if none move it much, the cause is more "
          "likely elsewhere (data/spec differences already listed in docs/input_audit.md, "
          "or the specification itself not reproducing in this particular year/regime).")


if __name__ == "__main__":
    main()

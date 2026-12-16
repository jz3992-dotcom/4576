"""Time one real fold (test year 1987, the smallest training set) and estimate the full run.

Runs 100 ENet+H iterations at one lambda, 20 GBRT+H trees, and one NN1 epoch on the GKX
920 covariates, on the device chosen by ``compute.device`` in the config. Then scales the
timings by the training rows of all 30 folds. Not part of the replication output.

    python scripts/benchmark_fold.py            # fold 1987
"""

import sys
import time

import numpy as np

from gkx import gpu, models, panel
from gkx.config import load_config


def mem_gb():
    try:
        import psutil

        return psutil.Process().memory_info().rss / 1e9
    except ImportError:
        return float("nan")


def sync(dev):
    if dev not in ("cpu", "torch_cpu"):
        import torch

        torch.cuda.synchronize()


def main(year=1987):
    cfg = load_config()
    dev = gpu.resolve_device(cfg)
    meta, design, _ = panel.load_design()
    splits = models.yearly_splits(cfg)
    sp = [s for s in splits if s.test_year == year][0]
    parts = {}
    for name, win in (("train", sp.train), ("val", sp.val)):
        rows = np.flatnonzero(models.in_window(meta["ret_month"], win).to_numpy())
        parts[name] = (design.take(rows), meta["exret"].to_numpy("float32")[rows])
    (dtr, ytr), (dva, yva) = parts["train"], parts["val"]
    n_all = [int(models.in_window(meta["ret_month"], s.train).sum()) for s in splits]
    scale = sum(n_all) / len(dtr)  # total training rows over 30 folds / rows in this fold
    print(f"device for ENet+H and NN1: {dev}")
    print(f"fold {year}: train {len(dtr):,} rows, val {len(dva):,}, covariates "
          f"{dtr.n_features}; 30 folds = {scale:.1f}x this fold's training rows", flush=True)
    xi = models.huber_xi(ytr, 0.999)

    # ENet+H
    t = time.time()
    if dev == "cpu":
        f = models._FactorizedLinear(dtr)
        L = models._lipschitz(f, dtr)
        t0 = time.time()
        _, _, _, it = models.enet_h_fit(dtr, ytr, 1e-3, 0.5, xi, f, L, max_iter=100, tol=0)
    else:
        import torch

        d = "cpu" if dev == "torch_cpu" else dev
        D = gpu.TDesign(dtr, d, torch.float64)
        y = torch.as_tensor(ytr, dtype=torch.float64, device=d)
        f = gpu._TFactorized(D)
        L = gpu._lipschitz(f, D)
        sync(dev)
        t0 = time.time()
        _, _, _, it = gpu.enet_h_fit(D, y, 1e-3, 0.5, xi, f, L, max_iter=100, tol=0)
        sync(dev)
        del D, y
    per_iter = (time.time() - t0) / it
    print(f"ENet+H: setup {t0 - t:.1f}s, {per_iter * 1e3:.1f} ms per iteration", flush=True)

    # GBRT+H (LightGBM, CPU)
    import lightgbm as lgb

    t = time.time()
    tr = models._lgb_dataset(dtr, ytr)
    va = models._lgb_dataset(dva, yva, reference=tr)
    tr.construct()
    va.construct()
    t_ds = time.time() - t
    t = time.time()
    lgb.train({"objective": "huber", "alpha": xi, "max_depth": 2, "num_leaves": 4,
               "learning_rate": 0.1, "boost_from_average": False, "metric": "l2",
               "num_threads": int(cfg.get("compute", {}).get("threads", 0)),
               "verbose": -1}, tr, num_boost_round=20, valid_sets=[va])
    per_tree = (time.time() - t) / 20
    print(f"GBRT+H: dataset {t_ds:.0f}s, {per_tree:.2f}s per tree, process memory "
          f"{mem_gb():.1f} GB", flush=True)
    del tr, va

    # NN1: one epoch incl. the validation pass
    t = time.time()
    if dev == "cpu":
        models._train_net(dtr, ytr, dva, yva, [32], 1e-4, 1e-3, 10000, 1, 1, seed=0)
    else:
        import torch

        d = "cpu" if dev == "torch_cpu" else dev
        Dtr, Dva = gpu.TDesign(dtr, d, torch.float32), gpu.TDesign(dva, d, torch.float32)
        y = torch.as_tensor(ytr, device=d)
        sync(dev)
        t = time.time()
        gpu._train_net(Dtr, y, Dva, yva, [32], 1e-4, 1e-3, 10000, 1, 1, seed=0)
        sync(dev)
    per_epoch = time.time() - t
    print(f"NN1: {per_epoch:.1f}s per epoch", flush=True)

    # Full-run estimates (replication only; E2 roughly doubles to triples this)
    n_lam = len(cfg["models"]["elastic_net"]["lambda"])
    nn = cfg["models"]["nn"]
    n_nn = len(nn["l1"]) * len(nn["learning_rate"]) * nn["n_ensemble"]
    gb = cfg["models"]["gbrt"]
    n_trees = len(gb["max_depth"]) * len(gb["learning_rate"]) * gb["max_trees"]
    h = 3600
    print("\nEstimated full replication (30 folds):")
    print(f"  ENet+H : {per_iter * scale * n_lam * 200 / h:5.1f} - "
          f"{per_iter * scale * n_lam * 1500 / h:5.1f} h  (200-1500 iterations per lambda)")
    print(f"  GBRT+H : {per_tree * scale * n_trees / h:5.1f} h  ({n_trees} trees per fold)")
    print(f"  NN1    : {per_epoch * scale * n_nn * 10 / h:5.1f} - "
          f"{per_epoch * scale * n_nn * 30 / h:5.1f} h  ({n_nn} nets per fold, "
          f"10-30 epochs each)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1987)

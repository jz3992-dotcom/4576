"""Chronological splits and the three model families.

Every model exposes ``tune_and_predict(Xtr, ytr, Xva, yva, Xte, cfg, seed)`` which
chooses hyperparameters on the validation sample only and returns test predictions,
the chosen parameters, and the full validation table.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from gkx.config import get_logger

log = get_logger("models")


# ---------------------------------------------------------------- splits
@dataclass(frozen=True)
class Split:
    test_year: int
    train: tuple[pd.Period, pd.Period]
    val: tuple[pd.Period, pd.Period]
    test: tuple[pd.Period, pd.Period]


def yearly_splits(cfg: dict) -> list[Split]:
    """Expanding train, fixed-length rolling validation, one test year. Keys = return month.

    Test year Y: train [start, Dec(Y-1-V)], val [Jan(Y-V), Dec(Y-1)], test [Jan Y, Dec Y].
    """
    s = cfg["splits"]
    V = s["val_years"]
    start = pd.Period(s["initial_train"][0], "M")
    y0, y1 = pd.Period(s["test"][0], "M").year, pd.Period(s["test"][1], "M").year
    out = []
    for y in range(y0, y1 + 1):
        out.append(Split(
            test_year=y,
            train=(start, pd.Period(f"{y - 1 - V}-12", "M")),
            val=(pd.Period(f"{y - V}-01", "M"), pd.Period(f"{y - 1}-12", "M")),
            test=(pd.Period(f"{y}-01", "M"), pd.Period(f"{y}-12", "M")),
        ))
    return out


def in_window(ret_month: pd.Series, window: tuple[pd.Period, pd.Period]) -> pd.Series:
    return (ret_month >= window[0]) & (ret_month <= window[1])


def _mse(y, yhat) -> float:
    return float(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2))


def _grid(d: dict, keys: list[str]) -> list[dict]:
    return [dict(zip(keys, v)) for v in itertools.product(*(d[k] for k in keys))]


# ---------------------------------------------------------------- design
@dataclass
class Design:
    """Inputs for one set of rows, from which the GKX covariates are built on demand.

    C: (n, 94) ranked characteristics c_{i,t}; M: (n, Px) macro predictors of the row's
    month, WITHOUT the constant; sic: (n,) industry index 0..n_ind-1 (-1 = missing).
    The covariate vector is z = [(1, M) (x) C, industry dummies]; with Px = 8 this has
    94 * 9 + 74 = 920 columns (GKX eq. 21). It is never stored for all rows at once.
    """

    C: np.ndarray
    M: np.ndarray
    sic: np.ndarray
    n_ind: int

    def __len__(self) -> int:
        return self.C.shape[0]

    @property
    def n_features(self) -> int:
        return self.C.shape[1] * (self.M.shape[1] + 1) + self.n_ind

    @property
    def Xc(self) -> np.ndarray:  # (n, Px + 1) with the constant first
        return np.concatenate([np.ones((len(self), 1), np.float32), self.M], axis=1)

    def take(self, rows) -> Design:
        return Design(np.ascontiguousarray(self.C[rows], dtype=np.float32),
                      np.ascontiguousarray(self.M[rows], dtype=np.float32),
                      np.asarray(self.sic[rows]), self.n_ind)

    def with_macro(self, extra: np.ndarray) -> Design:
        """Append macro columns (E2: standardized sigma_t)."""
        return Design(self.C, np.concatenate([self.M, extra.astype(np.float32)], axis=1),
                      self.sic, self.n_ind)

    def dummies(self, a: int = 0, b: int | None = None) -> np.ndarray:
        s = self.sic[a:b]
        D = np.zeros((len(s), self.n_ind), np.float32)
        ok = s >= 0
        D[np.flatnonzero(ok), s[ok]] = 1.0
        return D

    def features(self, a: int = 0, b: int | None = None) -> np.ndarray:
        """Explicit covariates for rows a..b (use in batches)."""
        from gkx.features import gkx_covariates

        return gkx_covariates(self.C[a:b], self.M[a:b], self.dummies(a, b))

    def batches(self, size: int = 100_000):
        for a in range(0, len(self), size):
            yield a, min(a + size, len(self))


def huber_xi(y: np.ndarray, q: float) -> float:
    """Huber threshold: the q-quantile of |y| in the training sample (Table A.5 says
    "xi = 99.9% quantile"; the quantity it is a quantile of is our reading)."""
    return float(np.quantile(np.abs(y), q))


# ---------------------------------------------------------------- ENet+H
class _FactorizedLinear:
    """Linear model on z = [x (x) c, dummies], evaluated without materializing z.

    pred = sum_{k,j} c_k x_j W_kj / S_kj + sum_d v_d / s_d * D_d + b
    W, v are the coefficients of the standardized covariates (each covariate divided by
    its training s.d. S, as in the authors' public code, MC_Reg.m); b = mean(y_train)
    is not penalized (the authors' code demeans y).
    """

    def __init__(self, d: Design):
        n = len(d)
        Xc = d.Xc
        m1 = d.C.T @ Xc / n                       # E[c_k x_j]
        m2 = (d.C ** 2).T @ (Xc ** 2) / n         # E[c_k^2 x_j^2]
        self.S = np.sqrt(np.maximum(m2 - m1 ** 2, 0)).astype(np.float32)
        self.S[self.S == 0] = 1.0
        p = np.bincount(d.sic[d.sic >= 0], minlength=d.n_ind) / n
        self.s = np.sqrt(p * (1 - p)).astype(np.float32)
        self.s[self.s == 0] = 1.0
        self.shape = (d.C.shape[1], Xc.shape[1], d.n_ind)

    def predict(self, d: Design, W, v, b):
        out = np.empty(len(d), np.float32)
        Weff, veff = (W / self.S).astype(np.float32), (v / self.s).astype(np.float32)
        for a, e in d.batches(500_000):
            Xc = np.concatenate([np.ones((e - a, 1), np.float32), d.M[a:e]], axis=1)
            r = ((d.C[a:e] @ Weff) * Xc).sum(1)
            s = d.sic[a:e]
            r[s >= 0] += veff[s[s >= 0]]
            out[a:e] = r + b
        return out

    def grad(self, d: Design, g):
        """Gradient wrt (W, v) given g = dLoss/dpred per row."""
        gW = np.zeros(self.shape[:2], np.float64)
        for a, e in d.batches(500_000):
            Xc = np.concatenate([np.ones((e - a, 1), np.float32), d.M[a:e]], axis=1)
            gW += d.C[a:e].T @ (Xc * g[a:e, None])
        ok = d.sic >= 0
        gv = np.bincount(d.sic[ok], weights=g[ok], minlength=self.shape[2])
        return (gW / self.S).astype(np.float32), (gv / self.s).astype(np.float32)


def _huber_psi(r, xi):
    """dH/dr for H(r) = r^2 (|r| <= xi), 2 xi |r| - xi^2 otherwise."""
    return np.where(np.abs(r) <= xi, 2 * r, 2 * xi * np.sign(r)).astype(np.float32)


def _lipschitz(f: _FactorizedLinear, d: Design, n_iter: int = 30, seed: int = 0,
               w: np.ndarray | None = None) -> float:
    """sigma_max(Z_std)^2 / n by power iteration, Z_std = standardized covariates.

    ``w``: optional per-row training weight (E2, proposal eq. 5-6). Feeding ``z * w``
    into ``f.grad`` makes the power iteration estimate the top eigenvalue of the
    WEIGHTED Gram matrix Z_std^T diag(w) Z_std / n, the correct Lipschitz bound for the
    reweighted loss (w = None/1 recovers the unweighted estimate exactly).
    """
    rng = np.random.default_rng(seed)
    W = rng.normal(size=f.shape[:2]).astype(np.float32)
    v = rng.normal(size=f.shape[2]).astype(np.float32)
    lam = 0.0
    for _ in range(n_iter):
        nrm = np.sqrt((W ** 2).sum() + (v ** 2).sum())
        W, v = W / nrm, v / nrm
        z = f.predict(d, W, v, 0.0)
        if w is not None:
            z = z * w
        W, v = f.grad(d, z)
        lam = float(np.sqrt((W ** 2).sum() + (v ** 2).sum()))
    return lam / len(d)


def enet_h_fit(d: Design, y, lam, rho, xi, f: _FactorizedLinear, L, W0=None, v0=None,
               max_iter=3000, tol=1e-10, w: np.ndarray | None = None):
    """Accelerated proximal gradient (Internet Appendix Algorithm 1) for
    (1/n) sum w_i H(y_i - g(z_i); xi) + lam (1 - rho) |theta|_1 + 0.5 lam rho |theta|_2^2.
    Step 1/L with L the Lipschitz constant of the (weighted) loss gradient.

    ``w``: optional per-row training weight (E2, proposal eq. 5-6), already normalized
    so its average is 1; ``w=None`` is the unweighted baseline (w_i = 1 for all i)."""
    n = len(d)
    b = float(y.mean())
    yc = y - b
    gamma = 1.0 / (2.0 * L)
    W = np.zeros(f.shape[:2], np.float32) if W0 is None else W0.copy()
    v = np.zeros(f.shape[2], np.float32) if v0 is None else v0.copy()
    Wm, vm = W.copy(), v.copy()           # momentum point
    t1, t2 = gamma * lam * (1 - rho), 1 + gamma * lam * rho
    for m in range(max_iter):
        r = yc - f.predict(d, Wm, vm, 0.0)
        psi = _huber_psi(r, xi)
        if w is not None:
            psi = psi * w
        gW, gv = f.grad(d, -psi / n)
        W_bar, v_bar = Wm - gamma * gW, vm - gamma * gv
        W_new = np.sign(W_bar) * np.maximum(np.abs(W_bar) - t1, 0) / t2
        v_new = np.sign(v_bar) * np.maximum(np.abs(v_bar) - t1, 0) / t2
        Wm_old, vm_old = Wm, vm
        Wm = W_new + m / (m + 3) * (W_new - W)
        vm = v_new + m / (m + 3) * (v_new - v)
        W, v = W_new, v_new
        dsq = ((Wm - Wm_old) ** 2).sum() + ((vm - vm_old) ** 2).sum()
        osq = (Wm_old ** 2).sum() + (vm_old ** 2).sum()
        if m > 0 and (dsq < tol * osq or dsq == 0):
            break
    return W, v, b, m + 1


def elastic_net(dtr, ytr, dva, yva, dout, cfg, seed=0, wtr=None):
    """ENet+H: Huber loss, rho = 0.5, lambda grid in (1e-4, 1e-1) (Table A.5).
    The lambda path runs from large to small with warm starts.

    ``wtr``: optional per-TRAINING-row weight (E2, proposal eq. 5-6); validation (for
    choosing lambda) and the output predictions are always unweighted."""
    from gkx.gpu import resolve_device

    dev = resolve_device(cfg)
    if dev != "cpu":
        from gkx import gpu

        return gpu.elastic_net(dtr, ytr, dva, yva, dout, cfg, seed=seed, device=dev, wtr=wtr)
    p = cfg["models"]["elastic_net"]
    xi = huber_xi(ytr, cfg["models"]["huber_quantile"]) if p["loss"] == "huber" else np.inf
    f = _FactorizedLinear(dtr)
    L = _lipschitz(f, dtr, seed=seed, w=wtr)
    rows, best, W, v = [], None, None, None
    for lam in sorted(p["lambda"], reverse=True):
        W, v, b, it = enet_h_fit(dtr, ytr, lam, p["rho"], xi, f, L, W, v,
                                 p["max_iter"], p["tol"], w=wtr)
        mse = _mse(yva, f.predict(dva, W, v, b))
        rows.append({"lambda": lam, "val_mse": mse, "iters": it, "xi": xi,
                     "n_nonzero": int((W != 0).sum() + (v != 0).sum())})
        if best is None or mse < best[0]:
            best = (mse, {"lambda": lam}, W.copy(), v.copy(), b)
    _, g, W, v, b = best
    return f.predict(dout, W, v, b), g, pd.DataFrame(rows)


# ---------------------------------------------------------------- GBRT+H
def _lgb_dataset(d: Design, y, reference=None, batch=100_000, weight=None):
    import lightgbm as lgb

    class Seq(lgb.Sequence):
        batch_size = batch

        def __len__(self):
            return len(d)

        def __getitem__(self, idx):
            if isinstance(idx, slice):  # LightGBM's Sequence API requires float64
                a, b, _ = idx.indices(len(d))
                return d.features(a, b).astype(np.float64)
            return d.features(idx, idx + 1)[0].astype(np.float64)

    return lgb.Dataset([Seq()], label=y, weight=weight, reference=reference,
                       free_raw_data=True, params={"max_bin": 255, "verbose": -1})


def _lgb_predict(booster, d: Design, n_iter: int) -> np.ndarray:
    out = np.empty(len(d), np.float32)
    for a, b in d.batches(100_000):
        out[a:b] = booster.predict(d.features(a, b), num_iteration=n_iter)
    return out


def _huber_fobj(xi):
    """Exact GKX Huber gradient/Hessian for LightGBM's custom-objective API.

    Internet Appendix eq. (6) / Algorithm 4: with residual r = y - F(x), the Huber
    pseudo-residual (negative gradient wrt r) is 2*clip(r, -xi, xi) -- the same
    ``_huber_psi`` used for ENet+H above, so both models now optimize the identical
    loss. LightGBM's built-in ``objective="huber"`` instead uses clip(r, -xi, xi)
    (no factor of 2) with Hessian fixed at 1 (see docs/reproduction_audit); that
    halves the effective step size at a given learning rate relative to the paper.

    Returned to LightGBM: grad = dLoss/dpred = -dH/dr = -psi(r, xi); Hessian is the
    quadratic region's curvature d^2H/dr^2 = 2, used as a CONSTANT Newton-step
    denominator (not only where |r| <= xi). With a constant Hessian, LightGBM's
    Newton leaf value -sum(grad)/sum(hess) reduces exactly to mean(psi(r, xi)/2)
    per leaf, i.e. classic Friedman gradient boosting fit by least squares to the
    paper's own pseudo-residual -- matching Algorithm 4 with no approximation left
    beyond LightGBM's histogram (max_bin) split search, which is unavoidable at
    this scale (an exact split search over 920 covariates x millions of rows is
    not computationally feasible; this is a different, documented approximation)."""
    def fobj(preds, train_data):
        r = train_data.get_label() - preds
        psi = _huber_psi(r, xi)
        return (-psi).astype(np.float64), np.full_like(preds, 2.0, dtype=np.float64)
    return fobj


def gbrt(dtr, ytr, dva, yva, dout, cfg, seed=0, wtr=None):
    """GBRT+H: Huber loss, depth {1, 2}, LR {0.01, 0.1}, #trees 1..1000 (Table A.5).
    g_0 = 0 (Internet Appendix Algorithm 4); no row or feature subsampling. Each
    (depth, LR) is fit once with 1000 trees and every tree count is scored on
    validation MSE.

    ``models.gbrt.objective`` selects the loss implementation:
      "exact_huber" (default): a custom LightGBM objective matching the paper's
        Huber gradient exactly (see ``_huber_fobj``) -- this is the fix for the
        documented GBRT+H discrepancy (docs/reproduction_audit).
      "lightgbm_builtin": the original built-in ``objective="huber"`` (clip, no
        factor of 2, Hessian fixed at 1) -- kept only so the two can be run
        side by side on the real data to isolate this factor's effect (see
        scripts/ablate_gbrt.py); not the default.

    ``wtr``: optional per-TRAINING-row weight (E2, proposal eq. 5-6), passed to
    LightGBM as the Dataset's sample weight -- LightGBM multiplies both the custom
    objective's returned gradient and Hessian by this weight before the Newton update,
    for any objective, built-in or custom, so this applies to ``exact_huber`` too.
    Validation (for choosing depth/LR/#trees) stays unweighted."""
    import lightgbm as lgb

    p = cfg["models"]["gbrt"]
    variant = p.get("objective", "exact_huber")
    xi = huber_xi(ytr, cfg["models"]["huber_quantile"])
    tr = _lgb_dataset(dtr, ytr, weight=wtr)
    va = _lgb_dataset(dva, yva, reference=tr)
    rows, best = [], None
    for depth, lr in itertools.product(p["max_depth"], p["learning_rate"]):
        params = {"max_depth": depth, "num_leaves": 2 ** depth,
                  "learning_rate": lr, "boost_from_average": False, "metric": "l2",
                  "seed": seed, "deterministic": True,
                  "num_threads": int(cfg.get("compute", {}).get("threads", 0)), "verbose": -1}
        if variant == "exact_huber":
            # LightGBM >= 4's train() takes a custom objective as a callable passed
            # as params["objective"] directly (the old separate fobj= kwarg to
            # train() was removed); predict() uses an identity link, as with "l2".
            params["objective"] = _huber_fobj(xi)
        elif variant == "lightgbm_builtin":
            params["objective"] = "huber" if p["loss"] == "huber" else "regression"
            params["alpha"] = xi
        else:
            raise ValueError(f"unknown models.gbrt.objective: {variant!r}")
        hist = {}
        booster = lgb.train(params, tr, num_boost_round=p["max_trees"], valid_sets=[va],
                            valid_names=["val"], callbacks=[lgb.record_evaluation(hist)])
        curve = np.asarray(hist["val"]["l2"])
        k = int(curve.argmin()) + 1
        rows.append({"max_depth": depth, "learning_rate": lr, "best_trees": k,
                     "val_mse": float(curve[k - 1]), "xi": xi, "objective": variant})
        if best is None or curve[k - 1] < best[0]:
            best = (float(curve[k - 1]), {"max_depth": depth, "learning_rate": lr,
                                          "n_trees": k}, booster)
    _, g, booster = best
    return _lgb_predict(booster, dout, g["n_trees"]), g, pd.DataFrame(rows)


# ---------------------------------------------------------------- NN1
def _make_net(n_in: int, hidden: list[int]):
    from torch import nn

    layers, d = [], n_in
    for h in hidden:  # GKX: linear -> batch norm -> ReLU
        layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU()]
        d = h
    out = nn.Linear(d, 1)
    # start at the zero forecast: returns are ~1% signal, default init gives O(1) outputs
    nn.init.zeros_(out.weight)
    nn.init.zeros_(out.bias)
    layers.append(out)
    return nn.Sequential(*layers)


def _predict_net(net, d: Design) -> np.ndarray:
    import torch

    out = np.empty(len(d), np.float32)
    with torch.no_grad():
        for a, b in d.batches(100_000):
            out[a:b] = net(torch.from_numpy(d.features(a, b))).numpy().ravel()
    return out


def _train_net(dtr, ytr, dva, yva, hidden, l1, lr, batch, max_epochs, patience, seed,
               wtr=None):
    """Adam (default betas) on (weighted) MSE + l1 * sum|W|; early stopping on
    validation MSE checked once per epoch (Internet Appendix Algorithms 5-6). Returns
    the net at its best epoch, that epoch, and its validation MSE.

    ``wtr``: optional per-TRAINING-row weight (E2, proposal eq. 5-6), already
    normalized so its average is 1; the mini-batch loss becomes the weighted mean
    sum(w_i * (yhat_i - y_i)^2) / sum(w_i) over the batch (``wtr=None`` recovers the
    plain ``torch.mean`` used for the baseline)."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = _make_net(dtr.n_features, hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    weights = [m.weight for m in net if isinstance(m, torch.nn.Linear)]
    y_t = torch.from_numpy(np.asarray(ytr, np.float32)).view(-1, 1)
    w_t = None if wtr is None else torch.from_numpy(np.asarray(wtr, np.float32)).view(-1, 1)
    best_mse, best_state, best_epoch, wait = np.inf, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        net.train()
        perm = rng.permutation(len(dtr))
        for i in range(0, len(perm), batch):
            idx = np.sort(perm[i:i + batch])
            if len(idx) < 2:  # batch norm needs more than one row
                continue
            sub = dtr.take(idx)
            xb = torch.from_numpy(sub.features())
            opt.zero_grad()
            sq = (net(xb) - y_t[idx]) ** 2
            if w_t is None:
                loss = torch.mean(sq)
            else:
                wb = w_t[idx]
                loss = (wb * sq).sum() / wb.sum()
            loss = loss + l1 * sum(w.abs().sum() for w in weights)
            loss.backward()
            opt.step()
        net.eval()
        mse = _mse(yva, _predict_net(net, dva))
        if mse < best_mse:
            best_mse, best_epoch, wait = mse, epoch, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, best_epoch, best_mse


def neural_net(dtr, ytr, dva, yva, dout, cfg, seed=0, wtr=None):
    """NN1 with l2 loss; L1 in (1e-5, 1e-3), LR {0.001, 0.01}, batch 10000, 100 epochs,
    patience 5, ensemble of 10 seeds (Table A.5). Each grid point is scored by the
    ensemble-average validation MSE.

    ``wtr``: optional per-TRAINING-row weight (E2, proposal eq. 5-6); validation (for
    early stopping and grid selection) is always unweighted."""
    from gkx.gpu import resolve_device

    dev = resolve_device(cfg)
    if dev != "cpu":
        from gkx import gpu

        return gpu.neural_net(dtr, ytr, dva, yva, dout, cfg, seed=seed, device=dev, wtr=wtr)
    p = cfg["models"]["nn"]
    rows, best = [], None
    for g in _grid(p, ["l1", "learning_rate"]):
        nets, epochs, va_pred = [], [], np.zeros(len(yva), np.float64)
        for k in range(p["n_ensemble"]):
            net, ep, _ = _train_net(dtr, ytr, dva, yva, p["hidden"], g["l1"],
                                    g["learning_rate"], p["batch_size"], p["max_epochs"],
                                    p["patience"], seed + k, wtr=wtr)
            nets.append(net)
            epochs.append(ep)
            va_pred += _predict_net(net, dva) / p["n_ensemble"]
        mse = _mse(yva, va_pred)
        rows.append({**g, "val_mse": mse, "mean_best_epoch": float(np.mean(epochs))})
        if best is None or mse < best[0]:
            best = (mse, g, nets)
    _, g, nets = best
    pred = np.mean([_predict_net(n, dout) for n in nets], axis=0)
    return pred, g, pd.DataFrame(rows)


MODELS = {"enet": elastic_net, "gbrt": gbrt, "nn": neural_net}


# ---------------------------------------------------------------- driver
def run_rolling(meta: pd.DataFrame, design: Design, model: str, cfg: dict,
                design_fn=None, row_filter=None, weight_fn=None,
                splits: list[Split] | None = None,
                tag: str | None = None, return_val: bool = False, checkpoint_dir=None):
    """Annual refits over the test period.

    meta: one row per stock-month with permno, month, ret_month, exret (+ sigma, ...).
    design: Design aligned with ``meta`` (C may be a memmap).
    design_fn(design_part, meta_part, split) -> Design: optional hook that changes the
        inputs of one part (interaction-feature variants: append standardized sigma_t
        as an extra macro variable).
    row_filter(meta_part, split, part) -> boolean mask: optional hook to train on a
        subset (the regime-specific variant). ``part`` is "train", "val", or "test".
    weight_fn(meta_train_part, split) -> per-row weight array: optional hook giving the
        TRAINING rows of this fold a sample weight (E2, proposal eq. 5-6, the
        volatility-weighted training objective). Never applied to validation or test
        rows: the fitted objective changes, not the evaluation sample.
    checkpoint_dir: if given, each fold's predictions are saved there and folds whose
        file exists are skipped, so an interrupted run can resume.
    Returns (test predictions, tuning log) and, if ``return_val``, also validation-period
    predictions of each fold's chosen model (tagged with ``test_year``). Validation
    predictions are used only for prespecified portfolio choices, never for testing.
    """
    fit = MODELS[model]
    name_ = tag or model
    if model in ("enet", "nn"):
        from gkx.gpu import resolve_device

        log.info("%s: compute device = %s", name_, resolve_device(cfg))
    splits = splits or yearly_splits(cfg)
    preds, tuning, val_preds = [], [], []
    if checkpoint_dir is not None:
        checkpoint_dir = checkpoint_dir / name_
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for sp in splits:
        ck = None if checkpoint_dir is None else checkpoint_dir / f"{sp.test_year}.pkl"
        if ck is not None and ck.exists():
            out, table, v = pd.read_pickle(ck)
            preds.append(out)
            tuning.append(table)
            if v is not None:
                val_preds.append(v)
            continue
        idx, mparts = {}, {}
        for name, win in (("train", sp.train), ("val", sp.val), ("test", sp.test)):
            mask = in_window(meta["ret_month"], win).to_numpy()
            rows = np.flatnonzero(mask)
            if row_filter is not None:
                rows = rows[np.asarray(row_filter(meta.iloc[rows], sp, name), dtype=bool)]
            idx[name] = rows
            mparts[name] = meta.iloc[rows]
        if min(len(r) for r in idx.values()) == 0:
            log.warning("%s %d: empty split, skipped", name_, sp.test_year)
            continue
        dp = {k: design.take(r) for k, r in idx.items()}
        if design_fn is not None:
            dp = {k: design_fn(dp[k], mparts[k], sp) for k in dp}
        y = {k: mparts[k]["exret"].to_numpy(dtype="float32") for k in dp}
        wtr = None
        if weight_fn is not None:
            wtr = np.asarray(weight_fn(mparts["train"], sp), dtype=np.float32)
        if return_val:
            d_out = Design(np.concatenate([dp["val"].C, dp["test"].C]),
                           np.concatenate([dp["val"].M, dp["test"].M]),
                           np.concatenate([dp["val"].sic, dp["test"].sic]), design.n_ind)
        else:
            d_out = dp["test"]
        yhat, best, table = fit(dp["train"], y["train"], dp["val"], y["val"], d_out, cfg,
                                seed=cfg["seed"] + sp.test_year, wtr=wtr)
        v = None
        if return_val:
            nv = len(dp["val"])
            v = mparts["val"][["permno", "month", "ret_month"]].copy()
            v["yhat"], v["model"], v["test_year"] = yhat[:nv], name_, sp.test_year
            val_preds.append(v)
            yhat = yhat[nv:]
        out = mparts["test"][["permno", "month", "ret_month"]].copy()
        out["yhat"] = yhat
        out["model"] = name_
        preds.append(out)
        table["test_year"], table["model"] = sp.test_year, name_
        table["chosen"] = [all(r.get(k) == val for k, val in best.items() if k in r)
                           for _, r in table.iterrows()]
        tuning.append(table)
        log.info("%s %d: n_train=%d n_val=%d n_test=%d p=%d best=%s", name_, sp.test_year,
                 len(idx["train"]), len(idx["val"]), len(idx["test"]),
                 dp["train"].n_features, best)
        if ck is not None:
            pd.to_pickle((out, table, v), ck)
        del dp, d_out, y

    def cat(x):
        return pd.concat(x, ignore_index=True) if x else pd.DataFrame()

    preds, tuning = cat(preds), cat(tuning)
    if return_val:
        return preds, tuning, cat(val_preds)
    return preds, tuning

"""GPU (PyTorch) versions of ENet+H and NN1.

Same estimators, objectives and hyperparameter grids as the NumPy/CPU code in
``gkx.models``; only the array backend differs. The 920 GKX covariates are still built
on demand, here on the device, from (characteristics, macro, industry index).

Selected by ``compute.device`` in the config ("auto" = CUDA if available, else CPU code).
The tests run these functions on device="cpu" and compare them with the NumPy versions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gkx.config import get_logger

log = get_logger("gpu")


def resolve_device(cfg: dict) -> str:
    """'cpu' means: use the NumPy code in gkx.models. Anything else: use this module."""
    want = str(cfg.get("compute", {}).get("device", "auto")).lower()
    if want == "cpu":
        return "cpu"
    if want == "torch_cpu":  # torch code on the CPU, for testing the GPU path without a GPU
        return "torch_cpu"
    import torch

    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if want.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("config asks for CUDA but torch.cuda.is_available() is False; "
                           "check the PyTorch install (see RUNBOOK.md)")
    return want


# ---------------------------------------------------------------- design on device
class TDesign:
    """Device copy of a gkx.models.Design: C (n, 94), M (n, Px), sic (n,) long."""

    def __init__(self, d, device, dtype):
        import torch

        device = "cpu" if device == "torch_cpu" else device
        self.C = torch.as_tensor(np.asarray(d.C), dtype=dtype, device=device)
        self.M = torch.as_tensor(np.asarray(d.M), dtype=dtype, device=device)
        self.sic = torch.as_tensor(np.asarray(d.sic).astype(np.int64), device=device)
        self.n_ind = d.n_ind
        self.n = self.C.shape[0]
        self.device, self.dtype = device, dtype

    @property
    def n_features(self) -> int:
        return self.C.shape[1] * (self.M.shape[1] + 1) + self.n_ind

    def Xc(self, rows=slice(None)):
        import torch

        M = self.M[rows]
        return torch.cat([torch.ones((M.shape[0], 1), dtype=self.dtype, device=self.device),
                          M], dim=1)

    def features(self, rows=slice(None)):
        """z = [(1, M) (x) C, industry dummies]; same column order as
        gkx.features.gkx_covariates (block j holds x_j * c)."""
        import torch

        C, Xc, s = self.C[rows], self.Xc(rows), self.sic[rows]
        Z = (Xc[:, :, None] * C[:, None, :]).reshape(C.shape[0], -1)
        D = torch.nn.functional.one_hot(s.clamp(min=0), self.n_ind).to(self.dtype)
        D = D * (s >= 0).to(self.dtype)[:, None]
        return torch.cat([Z, D], dim=1)


# ---------------------------------------------------------------- ENet+H
class _TFactorized:
    """Torch twin of gkx.models._FactorizedLinear (float64)."""

    def __init__(self, d: TDesign):
        import torch

        n = d.n
        Xc = d.Xc()
        m1 = d.C.T @ Xc / n
        m2 = (d.C ** 2).T @ (Xc ** 2) / n
        self.S = torch.sqrt(torch.clamp(m2 - m1 ** 2, min=0))
        self.S[self.S == 0] = 1.0
        ok = d.sic >= 0
        p = torch.bincount(d.sic[ok], minlength=d.n_ind).to(d.dtype) / n
        self.s = torch.sqrt(p * (1 - p))
        self.s[self.s == 0] = 1.0
        self.shape = (d.C.shape[1], Xc.shape[1], d.n_ind)

    def predict(self, d: TDesign, W, v, b, chunk=2_000_000):
        import torch

        Weff, veff = W / self.S, v / self.s
        out = torch.empty(d.n, dtype=d.dtype, device=d.device)
        for a in range(0, d.n, chunk):
            rows = slice(a, min(a + chunk, d.n))
            r = ((d.C[rows] @ Weff) * d.Xc(rows)).sum(1)
            s = d.sic[rows]
            r = r + torch.where(s >= 0, veff[s.clamp(min=0)], torch.zeros_like(r))
            out[rows] = r + b
        return out

    def grad(self, d: TDesign, g, chunk=2_000_000):
        import torch

        gW = torch.zeros(self.shape[:2], dtype=d.dtype, device=d.device)
        for a in range(0, d.n, chunk):
            rows = slice(a, min(a + chunk, d.n))
            gW += d.C[rows].T @ (d.Xc(rows) * g[rows, None])
        ok = d.sic >= 0
        gv = torch.bincount(d.sic[ok], weights=g[ok], minlength=self.shape[2])
        return gW / self.S, gv / self.s


def _psi(r, xi):
    import torch

    return torch.where(r.abs() <= xi, 2 * r, 2 * xi * torch.sign(r))


def _lipschitz(f: _TFactorized, d: TDesign, n_iter: int = 30, seed: int = 0,
               w=None) -> float:
    """``w``: optional per-row training weight tensor (E2, proposal eq. 5-6); see the
    NumPy version in gkx.models for why this correctly weights the power iteration."""
    rng = np.random.default_rng(seed)  # same start as the NumPy version
    import torch

    W = torch.as_tensor(rng.normal(size=f.shape[:2]), dtype=d.dtype, device=d.device)
    v = torch.as_tensor(rng.normal(size=f.shape[2]), dtype=d.dtype, device=d.device)
    lam = 0.0
    for _ in range(n_iter):
        nrm = torch.sqrt((W ** 2).sum() + (v ** 2).sum())
        W, v = W / nrm, v / nrm
        z = f.predict(d, W, v, 0.0)
        if w is not None:
            z = z * w
        W, v = f.grad(d, z)
        lam = float(torch.sqrt((W ** 2).sum() + (v ** 2).sum()))
    return lam / d.n


def enet_h_fit(d: TDesign, y, lam, rho, xi, f: _TFactorized, L, W0=None, v0=None,
               max_iter=3000, tol=1e-10, w=None):
    """Accelerated proximal gradient; line-for-line the same as gkx.models.enet_h_fit,
    including the optional per-row training weight ``w`` (E2, proposal eq. 5-6)."""
    import torch

    n = d.n
    b = float(y.mean())
    yc = y - b
    gamma = 1.0 / (2.0 * L)
    W = torch.zeros(f.shape[:2], dtype=d.dtype, device=d.device) if W0 is None else W0.clone()
    v = torch.zeros(f.shape[2], dtype=d.dtype, device=d.device) if v0 is None else v0.clone()
    Wm, vm = W.clone(), v.clone()
    t1, t2 = gamma * lam * (1 - rho), 1 + gamma * lam * rho
    m = 0
    for m in range(max_iter):
        r = yc - f.predict(d, Wm, vm, 0.0)
        psi = _psi(r, xi)
        if w is not None:
            psi = psi * w
        gW, gv = f.grad(d, -psi / n)
        W_bar, v_bar = Wm - gamma * gW, vm - gamma * gv
        W_new = torch.sign(W_bar) * torch.clamp(W_bar.abs() - t1, min=0) / t2
        v_new = torch.sign(v_bar) * torch.clamp(v_bar.abs() - t1, min=0) / t2
        Wm_old, vm_old = Wm, vm
        Wm = W_new + m / (m + 3) * (W_new - W)
        vm = v_new + m / (m + 3) * (v_new - v)
        W, v = W_new, v_new
        dsq = float(((Wm - Wm_old) ** 2).sum() + ((vm - vm_old) ** 2).sum())
        osq = float((Wm_old ** 2).sum() + (vm_old ** 2).sum())
        if m > 0 and (dsq < tol * osq or dsq == 0):
            break
    return W, v, b, m + 1


def elastic_net(dtr, ytr, dva, yva, dout, cfg, seed=0, device="cuda", wtr=None):
    """ENet+H on the device (float64). Same grid, warm starts and selection rule as
    gkx.models.elastic_net, including the optional ``wtr`` training weight (E2)."""
    device = "cpu" if device == "torch_cpu" else device
    import torch

    from gkx.models import _mse, huber_xi

    p = cfg["models"]["elastic_net"]
    xi = huber_xi(ytr, cfg["models"]["huber_quantile"]) if p["loss"] == "huber" else np.inf
    dt = torch.float64
    Dtr, Dva = TDesign(dtr, device, dt), TDesign(dva, device, dt)
    y = torch.as_tensor(np.asarray(ytr), dtype=dt, device=device)
    w = None if wtr is None else torch.as_tensor(np.asarray(wtr), dtype=dt, device=device)
    f = _TFactorized(Dtr)
    L = _lipschitz(f, Dtr, seed=seed, w=w)
    rows, best, W, v = [], None, None, None
    for lam in sorted(p["lambda"], reverse=True):
        W, v, b, it = enet_h_fit(Dtr, y, lam, p["rho"], xi, f, L, W, v,
                                 p["max_iter"], p["tol"], w=w)
        mse = _mse(yva, f.predict(Dva, W, v, b).cpu().numpy())
        rows.append({"lambda": lam, "val_mse": mse, "iters": it, "xi": xi,
                     "n_nonzero": int((W != 0).sum() + (v != 0).sum())})
        if best is None or mse < best[0]:
            best = (mse, {"lambda": lam}, W.clone(), v.clone(), b)
    _, g, W, v, b = best
    del Dtr, Dva, y
    Dout = TDesign(dout, device, dt)
    pred = f.predict(Dout, W, v, b).cpu().numpy().astype(np.float32)
    return pred, g, pd.DataFrame(rows)


# ---------------------------------------------------------------- NN1
def _predict_net(net, d: TDesign, chunk=200_000) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for a in range(0, d.n, chunk):
            out.append(net(d.features(slice(a, min(a + chunk, d.n)))).ravel())
    return torch.cat(out).cpu().numpy() if out else np.zeros(0, np.float32)


def _train_net(Dtr, y, Dva, yva, hidden, l1, lr, batch, max_epochs, patience, seed,
               wtr=None):
    """Same algorithm as gkx.models._train_net: Adam (default betas), (weighted)
    MSE + l1 * sum|W|, one validation check per epoch, stop after ``patience`` epochs
    without improvement, return the best epoch's weights. ``wtr``: optional per-row
    training weight tensor (E2, proposal eq. 5-6; see the NumPy version)."""
    import torch

    from gkx.models import _make_net, _mse

    torch.manual_seed(seed)
    gen = torch.Generator(device=Dtr.device).manual_seed(seed)
    net = _make_net(Dtr.n_features, hidden).to(Dtr.device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    weights = [m.weight for m in net if isinstance(m, torch.nn.Linear)]
    best_mse, best_state, best_epoch, wait = np.inf, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        net.train()
        perm = torch.randperm(Dtr.n, generator=gen, device=Dtr.device)
        for i in range(0, Dtr.n, batch):
            idx = perm[i:i + batch]
            if idx.numel() < 2:  # batch norm needs more than one row
                continue
            opt.zero_grad(set_to_none=True)
            sq = (net(Dtr.features(idx)).ravel() - y[idx]) ** 2
            if wtr is None:
                loss = torch.mean(sq)
            else:
                wb = wtr[idx]
                loss = (wb * sq).sum() / wb.sum()
            loss = loss + l1 * sum(w.abs().sum() for w in weights)
            loss.backward()
            opt.step()
        net.eval()
        mse = _mse(yva, _predict_net(net, Dva))
        if mse < best_mse:
            best_mse, best_epoch, wait = mse, epoch, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, best_epoch, best_mse


def neural_net(dtr, ytr, dva, yva, dout, cfg, seed=0, device="cuda", wtr=None):
    """NN1 on the device. Same grid, ensemble and selection rule as
    gkx.models.neural_net (each grid point scored by ensemble-average validation MSE),
    including the optional ``wtr`` training weight (E2)."""
    device = "cpu" if device == "torch_cpu" else device
    import torch

    from gkx.models import _grid, _mse

    p = cfg["models"]["nn"]
    dt = torch.float32
    Dtr, Dva = TDesign(dtr, device, dt), TDesign(dva, device, dt)
    y = torch.as_tensor(np.asarray(ytr), dtype=dt, device=device)
    w = None if wtr is None else torch.as_tensor(np.asarray(wtr), dtype=dt, device=device)
    rows, best = [], None
    for g in _grid(p, ["l1", "learning_rate"]):
        nets, epochs, va_pred = [], [], np.zeros(len(yva), np.float64)
        for k in range(p["n_ensemble"]):
            net, ep, _ = _train_net(Dtr, y, Dva, yva, p["hidden"], g["l1"],
                                    g["learning_rate"], p["batch_size"], p["max_epochs"],
                                    p["patience"], seed + k, wtr=w)
            nets.append(net)
            epochs.append(ep)
            va_pred += _predict_net(net, Dva) / p["n_ensemble"]
        mse = _mse(yva, va_pred)
        rows.append({**g, "val_mse": mse, "mean_best_epoch": float(np.mean(epochs))})
        if best is None or mse < best[0]:
            best = (mse, g, nets)
        else:
            del nets
    _, g, nets = best
    del Dtr, Dva, y
    Dout = TDesign(dout, device, dt)
    pred = np.mean([_predict_net(n, Dout) for n in nets], axis=0)
    return pred.astype(np.float32), g, pd.DataFrame(rows)

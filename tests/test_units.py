"""Unit sanity checks for formulas that are easy to get wrong."""

import numpy as np
import pandas as pd
import pytest

from gkx import data, features, models, pipeline
from gkx import evaluation as ev


def test_r2_oos_benchmarks():
    y = np.array([0.02, -0.01, 0.03])
    assert ev.r2_oos(y, y) == pytest.approx(1.0)
    assert ev.r2_oos(y, np.zeros(3)) == pytest.approx(0.0)  # zero forecast benchmark


def test_rank_transform_range_and_missing():
    df = pd.DataFrame({"month": pd.PeriodIndex(["2000-01"] * 5 + ["2000-02"], freq="M"),
                       "x": [1.0, 2.0, np.nan, 3.0, 5.0, 7.0]})
    out = features.rank_transform(df, ["x"])
    jan = out[out["month"] == pd.Period("2000-01", "M")]["x"].tolist()
    assert jan[0] == -1 and jan[4] == 1
    # median imputation (float32 precision)
    assert jan[2] == pytest.approx(np.median([-1, -1 / 3, 1 / 3, 1]), abs=1e-6)
    assert out["x"].iloc[5] == 0  # single stock in month -> midpoint


def test_splits_match_proposal(cfg):
    cfg["splits"]["test"] = ["1987-01", "2016-12"]
    sp = models.yearly_splits(cfg)
    assert len(sp) == 30
    s0 = sp[0]
    assert str(s0.train[1]) == "1974-12" and str(s0.val[0]) == "1975-01"
    assert str(s0.val[1]) == "1986-12" and str(s0.test[0]) == "1987-01"
    for s in sp:
        assert s.train[1] < s.val[0] and s.val[1] < s.test[0]
        assert (s.val[1].year - s.val[0].year + 1) == 12


def test_delisting_combination(cfg):
    msf = pd.DataFrame({"permno": [1, 1, 2], "date": pd.to_datetime(
        ["2000-01-31", "2000-02-29", "2000-02-29"]), "ret": [0.10, np.nan, 0.05],
        "retx": 0, "prc": [-10, 10, 20], "shrout": 1000, "vol": 1, "shrcd": 10,
        "exchcd": 1, "siccd": 1000})
    dl = pd.DataFrame({"permno": [1, 2], "dlstdt": pd.to_datetime(["2000-01-31", "2000-02-15"]),
                       "dlret": [-0.5, np.nan], "dlstcd": [550, 550]})
    out = data.build_monthly_returns(msf, dl, cfg).set_index(["permno", "month"])
    assert out.loc[(1, pd.Period("2000-01", "M")), "ret_total"] == pytest.approx(1.1 * 0.5 - 1)
    row2 = out.loc[(2, pd.Period("2000-02", "M"))]
    assert row2["ret_total"] == pytest.approx(0.05) and row2["dlret_missing"]  # not zero-filled
    assert out.loc[(1, pd.Period("2000-01", "M")), "me"] == pytest.approx(10.0)  # |prc|*shrout/1e3


def test_regime_cutoff_has_no_lookahead():
    m = pd.period_range("1980-01", "1990-12", freq="M")
    s = pd.Series(np.linspace(0.1, 0.3, len(m)), index=m)
    c1 = features.regime_cutoff(s, 1987, "1980-01")
    s2 = s.copy()
    s2.loc["1987-01":] = 10.0  # change the future
    assert features.regime_cutoff(s2, 1987, "1980-01") == c1


def test_market_volatility_formula():
    m = pd.period_range("2000-01", "2001-12", freq="M")
    msi = pd.DataFrame({"date": m.to_timestamp(how="end"), "vwretd": np.arange(24) / 100})
    s = data.market_volatility(msi, 12)
    expect = np.sqrt(12) * np.std(np.arange(12) / 100, ddof=1)
    assert s.iloc[11] == pytest.approx(expect) and s.iloc[:11].isna().all()


def test_turnover_two_stock_example():
    # month 1: long A 50/50 with B; A returns +100%, B 0% -> drift to 2/3, 1/3
    # month 2: target 50/50 again -> turnover in long leg = |0.5-2/3| + |0.5-1/3| = 1/3
    w = pd.DataFrame({
        "permno": [1, 2, 3, 1, 2, 3], "month": pd.PeriodIndex(["2000-01"] * 3 + ["2000-02"] * 3,
                                                               freq="M"),
        "leg": ["L", "L", "S", "L", "L", "S"], "w": [0.5, 0.5, 1.0, 0.5, 0.5, 1.0],
        "ret_next": [1.0, 0.0, 0.1, 0.0, 0.0, 0.0], "spread": [0.01] * 6})
    res = ev.portfolio_returns(w)
    feb = res.loc[pd.Period("2000-02", "M")]
    assert feb["turnover"] == pytest.approx(1 / 3)
    assert feb["tc_spread"] == pytest.approx(0.005 * 1 / 3)
    assert res.loc[pd.Period("2000-01", "M"), "gross"] == pytest.approx(0.5 - 0.1)
    assert np.isnan(res.loc[pd.Period("2000-01", "M"), "turnover"])


def test_breakeven_cost():
    res = pd.DataFrame({"gross": [np.nan, 0.01, 0.01], "turnover": [np.nan, 0.5, 0.5],
                        "tc_spread": [np.nan, 0.0, 0.0]})
    res.loc[0, "gross"] = 0.5  # first month has no turnover and is excluded
    t = ev.cost_table(res, [0])
    assert t["breakeven_bps"].iloc[0] == pytest.approx(200.0)  # 0.02 / 1.0


def test_abdi_ranaldo_recovers_spread():
    """Simulate a Roll-type market: close at bid or ask, high/low from ask/bid paths."""
    rng = np.random.default_rng(1)
    S, n_days, n_intra = 0.02, 21 * 12 * 5, 50
    rows, logp = [], np.log(50.0)
    days = pd.bdate_range("2000-01-03", periods=n_days)
    for d in days:
        path = logp + np.cumsum(rng.normal(0, 0.01 / np.sqrt(n_intra), n_intra))
        side = rng.choice([-1, 1], n_intra)
        trades = path + side * S / 2
        rows.append({"permno": 1, "date": d, "prc": np.exp(trades[-1]),
                     "askhi": np.exp(trades.max()), "bidlo": np.exp(trades.min())})
        logp = path[-1]
    est = data.abdi_ranaldo_monthly(pd.DataFrame(rows))["spread"].mean()
    assert est == pytest.approx(S, rel=0.35)


def test_gkx_covariates_layout():
    """z = (1, x) (x) c then dummies: 94 * 9 + 74 = 920, first block is c itself."""
    rng = np.random.default_rng(0)
    C = rng.uniform(-1, 1, (5, 94)).astype("float32")
    M = rng.normal(size=(5, 8)).astype("float32")
    D = np.eye(74, dtype="float32")[[0, 3, 3, 10, 73]]
    Z = features.gkx_covariates(C, M, D)
    assert Z.shape == (5, 920)
    assert np.allclose(Z[:, :94], C)
    for j in range(8):
        assert np.allclose(Z[:, 94 * (j + 1):94 * (j + 2)], C * M[:, [j]])
    assert np.allclose(Z[:, 846:], D)
    names = features.gkx_covariate_names([f"c{k}" for k in range(94)],
                                         [f"m{j}" for j in range(8)],
                                         [f"d{k}" for k in range(74)])
    assert len(names) == 920 and names[94] == "c0*m0" and names[-1] == "d73"


def test_design_features_match_explicit():
    rng = np.random.default_rng(1)
    C = rng.uniform(-1, 1, (7, 94)).astype("float32")
    M = rng.normal(size=(7, 8)).astype("float32")
    sic = np.array([0, 5, -1, 73, 5, 2, 1], dtype="int16")
    d = models.Design(C, M, sic, 74)
    D = np.zeros((7, 74), "float32")
    D[[0, 1, 3, 4, 5, 6], [0, 5, 73, 5, 2, 1]] = 1
    assert d.n_features == 920
    assert np.allclose(d.features(), features.gkx_covariates(C, M, D))
    assert np.allclose(d.features(2, 5), features.gkx_covariates(C, M, D)[2:5])


def test_factorized_linear_matches_explicit():
    """The ENet+H factorized prediction/gradient equal the explicit 920-column ones."""
    rng = np.random.default_rng(2)
    n = 400
    d = models.Design(rng.uniform(-1, 1, (n, 94)).astype("float32"),
                      rng.normal(size=(n, 8)).astype("float32"),
                      rng.integers(-1, 74, n).astype("int16"), 74)
    f = models._FactorizedLinear(d)
    W = rng.normal(size=(94, 9)).astype("float32")
    v = rng.normal(size=74).astype("float32")
    Z = d.features()
    sd = np.concatenate([f.S.T.ravel(), f.s])  # column order: block j holds c * x_j
    theta = np.concatenate([W.T.ravel(), v])
    explicit = (Z / sd) @ theta + 0.5
    assert np.allclose(f.predict(d, W, v, 0.5), explicit, atol=1e-3)
    g = rng.normal(size=n).astype("float32")
    gW, gv = f.grad(d, g)
    g_explicit = (Z / sd).T @ g
    assert np.allclose(np.concatenate([gW.T.ravel(), gv]), g_explicit, rtol=1e-3, atol=1e-3)


def test_enet_h_recovers_sparse_signal():
    """With a sparse true model, ENet+H at small lambda fits it; at large lambda it
    shrinks everything to zero (the forecast becomes the training mean)."""
    rng = np.random.default_rng(3)
    n = 4000
    d = models.Design(rng.uniform(-1, 1, (n, 94)).astype("float32"),
                      rng.normal(size=(n, 8)).astype("float32"),
                      rng.integers(0, 74, n).astype("int16"), 74)
    y = (0.05 * d.C[:, 0] - 0.04 * d.C[:, 1] * d.M[:, 0]
         + rng.normal(0, 0.01, n)).astype("float32")
    f = models._FactorizedLinear(d)
    L = models._lipschitz(f, d)
    W, v, b, _ = models.enet_h_fit(d, y, 1e-5, 0.5, np.inf, f, L, max_iter=2000, tol=1e-12)
    r2 = 1 - np.mean((y - f.predict(d, W, v, b)) ** 2) / np.var(y)
    assert r2 > 0.8
    W, v, b, _ = models.enet_h_fit(d, y, 10.0, 0.5, np.inf, f, L, max_iter=200)
    assert np.all(W == 0) and np.all(v == 0)


# ---------------------------------------------------------------- GPU (torch) backend
def _rand_design(n, seed):
    rng = np.random.default_rng(seed)
    return models.Design(rng.uniform(-1, 1, (n, 94)).astype("float32"),
                         rng.normal(size=(n, 8)).astype("float32"),
                         rng.integers(-1, 74, n).astype("int16"), 74)


def test_torch_features_match_numpy():
    import torch

    from gkx import gpu

    d = _rand_design(300, 10)
    t = gpu.TDesign(d, "cpu", torch.float64)
    assert t.n_features == 920
    assert np.allclose(t.features().numpy(), d.features(), atol=1e-6)
    idx = torch.tensor([5, 0, 299, 17])
    assert np.allclose(t.features(idx).numpy(), d.features()[[5, 0, 299, 17]], atol=1e-6)


def test_torch_factorized_matches_numpy():
    import torch

    from gkx import gpu

    d = _rand_design(500, 11)
    f = models._FactorizedLinear(d)
    tf = gpu._TFactorized(gpu.TDesign(d, "cpu", torch.float64))
    assert np.allclose(tf.S.numpy(), f.S, rtol=1e-4) and np.allclose(tf.s.numpy(), f.s)
    rng = np.random.default_rng(0)
    W, v = rng.normal(size=(94, 9)), rng.normal(size=74)
    td = gpu.TDesign(d, "cpu", torch.float64)
    a = tf.predict(td, torch.tensor(W), torch.tensor(v), 0.3).numpy()
    b = f.predict(d, W.astype("float32"), v.astype("float32"), 0.3)
    assert np.allclose(a, b, atol=1e-3)
    g = rng.normal(size=500)
    gW, gv = tf.grad(td, torch.tensor(g))
    nW, nv = f.grad(d, g.astype("float32"))
    assert np.allclose(gW.numpy(), nW, rtol=1e-3, atol=1e-3)
    assert np.allclose(gv.numpy(), nv, rtol=1e-3, atol=1e-3)


def test_torch_enet_matches_numpy():
    """Same lambda path, same choice, near-identical forecasts on CPU and torch."""
    from gkx import gpu

    rng = np.random.default_rng(12)
    dtr, dva, dte = _rand_design(3000, 1), _rand_design(1000, 2), _rand_design(500, 3)
    beta = lambda d: 0.05 * d.C[:, 0] - 0.04 * d.C[:, 1] * d.M[:, 0]  # noqa: E731
    ytr = (beta(dtr) + rng.normal(0, 0.05, 3000)).astype("float32")
    yva = (beta(dva) + rng.normal(0, 0.05, 1000)).astype("float32")
    cfg = {"models": {"huber_quantile": 0.999,
                      "elastic_net": {"loss": "huber", "rho": 0.5, "lambda": [1e-2, 1e-3, 1e-4],
                                      "max_iter": 500, "tol": 1e-10}},
           "compute": {"device": "cpu"}}
    p_np, g_np, t_np = models.elastic_net(dtr, ytr, dva, yva, dte, cfg, seed=0)
    p_t, g_t, t_t = gpu.elastic_net(dtr, ytr, dva, yva, dte, cfg, seed=0, device="cpu")
    assert g_np == g_t
    assert np.allclose(t_np["val_mse"], t_t["val_mse"], rtol=1e-3)
    assert np.corrcoef(p_np, p_t)[0, 1] > 0.999
    assert np.max(np.abs(p_np - p_t)) < 1e-3


def test_torch_nn_learns_signal():
    from gkx import gpu

    rng = np.random.default_rng(13)
    dtr, dva, dte = _rand_design(6000, 4), _rand_design(2000, 5), _rand_design(2000, 6)
    f = lambda d: 0.5 * np.maximum(d.C[:, 0], 0) - 0.3 * d.C[:, 1] * d.M[:, 0]  # noqa: E731
    ytr = (f(dtr) + rng.normal(0, 0.1, 6000)).astype("float32")
    yva = (f(dva) + rng.normal(0, 0.1, 2000)).astype("float32")
    cfg = {"models": {"nn": {"hidden": [32], "l1": [1e-5], "learning_rate": [1e-2],
                             "batch_size": 500, "max_epochs": 30, "patience": 5,
                             "n_ensemble": 2}}}
    pred, g, table = gpu.neural_net(dtr, ytr, dva, yva, dte, cfg, seed=0, device="cpu")
    r2 = 1 - np.mean((f(dte) - pred) ** 2) / np.var(f(dte))
    assert pred.shape == (2000,) and r2 > 0.6 and len(table) == 1


# ---------------------------------------------------------------- GBRT+H
def test_huber_fobj_matches_closed_form_derivative():
    """The custom LightGBM objective's (grad, hess) must equal the exact Huber
    derivative used for ENet+H (_huber_psi), for residuals on both sides of +-xi.
    grad returned to LightGBM is dLoss/dpred = -dH/dr; hess is the constant 2.0
    Newton-step denominator (see docs/reproduction_audit and models.gbrt docstring)."""
    xi = 0.5
    r = np.array([-2.0, -0.5 - 1e-6, -0.3, 0.0, 0.3, 0.5 + 1e-6, 2.0], dtype=np.float32)
    y = r  # preds = 0 so that residual = y - preds = r exactly
    preds = np.zeros_like(y)

    class _FakeDataset:
        def get_label(self):
            return y

    grad, hess = models._huber_fobj(xi)(preds, _FakeDataset())
    expected_grad = -models._huber_psi(r, xi)
    assert np.allclose(grad, expected_grad, atol=1e-5)
    assert np.all(hess == 2.0)
    # hand-computed closed form: grad = -dH/dr, dH/dr = 2r for |r|<=xi, else 2*xi*sign(r)
    assert np.allclose(grad, [1.0, 1.0, 0.6, 0.0, -0.6, -1.0, -1.0], atol=1e-5)


def test_gbrt_objective_variants_are_equivalent_under_default_regularization():
    """With LightGBM's default lambda_l2=0, a leaf's Newton step -sum(grad)/sum(hess)
    is invariant to uniformly rescaling (grad, hess) by the same positive constant.
    The paper-exact objective (grad=-2*clip, hess=2) and LightGBM's built-in "huber"
    (grad=-clip, hess=1) differ by exactly that constant, so they must train
    identical trees. This is a verified, documented finding (docs/reproduction_audit):
    the gradient-scale discrepancy does NOT explain GBRT+H's negative R2 on the real
    data; it is not, by itself, a bug to fix for that purpose."""
    rng = np.random.default_rng(7)
    n = 3000
    d = models.Design(rng.uniform(-1, 1, (n, 94)).astype("float32"),
                      rng.normal(size=(n, 8)).astype("float32"),
                      rng.integers(0, 74, n).astype("int16"), 74)
    y = (0.01 * np.tanh(3 * d.C[:, 0]) + 0.02 * d.C[:, 1] * d.M[:, 0]
         + rng.normal(0, 0.05, n)).astype("float32")
    dtr = d.take(np.arange(0, 1500))
    dva = d.take(np.arange(1500, 2250))
    dte = d.take(np.arange(2250, 3000))
    ytr, yva = y[:1500], y[1500:2250]
    base = {"loss": "huber", "max_depth": [1, 2], "learning_rate": [0.1], "max_trees": 60}
    cfg = lambda variant: {"models": {"huber_quantile": 0.999,  # noqa: E731
                                      "gbrt": {**base, "objective": variant}},
                           "compute": {"threads": 0}}
    p_exact, g_exact, _ = models.gbrt(dtr, ytr, dva, yva, dte, cfg("exact_huber"), seed=0)
    p_builtin, g_builtin, _ = models.gbrt(dtr, ytr, dva, yva, dte, cfg("lightgbm_builtin"), seed=0)
    assert g_exact["n_trees"] == g_builtin["n_trees"]
    assert np.allclose(p_exact, p_builtin, atol=1e-4)


def test_gbrt_unknown_objective_rejected():
    rng = np.random.default_rng(1)
    d = models.Design(rng.uniform(-1, 1, (200, 94)).astype("float32"),
                      rng.normal(size=(200, 8)).astype("float32"),
                      rng.integers(0, 74, 200).astype("int16"), 74)
    y = rng.normal(0, 0.05, 200).astype("float32")
    cfg = {"models": {"huber_quantile": 0.999,
                      "gbrt": {"loss": "huber", "max_depth": [1], "learning_rate": [0.1],
                               "max_trees": 5, "objective": "not_a_real_objective"}},
           "compute": {"threads": 0}}
    with pytest.raises(ValueError):
        models.gbrt(d, y, d, y, d, cfg, seed=0)


# ---------------------------------------------------------------- E2: volatility-weighted training
def test_volatility_training_weight_alpha_zero_is_uniform():
    sigma = pd.Series(np.linspace(0.01, 0.05, 24),
                      index=pd.period_range("1980-01", periods=24, freq="M"))
    meta_train = pd.DataFrame({"sigma": np.linspace(0.01, 0.05, 50)})
    w = features.volatility_training_weight(meta_train, sigma, test_year=1983,
                                            history_start="1980-01", alpha=0.0)
    assert np.allclose(w, 1.0)


def test_volatility_training_weight_upweights_high_and_averages_to_one():
    sigma = pd.Series(np.linspace(0.01, 0.05, 24),
                      index=pd.period_range("1980-01", periods=24, freq="M"))
    cutoff = features.regime_cutoff(sigma, 1983, "1980-01")
    rng = np.random.default_rng(5)
    sig_vals = rng.uniform(cutoff - 0.02, cutoff + 0.02, 200)
    meta_train = pd.DataFrame({"sigma": sig_vals})
    w = features.volatility_training_weight(meta_train, sigma, 1983, "1980-01", alpha=1.0)
    high = sig_vals > cutoff
    assert high.any() and (~high).any()
    assert np.allclose(w[high], w[high][0]) and np.allclose(w[~high], w[~high][0])
    assert w[high][0] / w[~high][0] == pytest.approx(2.0, rel=1e-6)  # alpha=1 -> num 2 vs 1
    assert w.mean() == pytest.approx(1.0, abs=1e-6)


def test_weighted_enet_shifts_fit_toward_upweighted_group():
    """Two equal-and-opposite-signal halves cancel in the unweighted fit; up-weighting
    one half must shift the forecast toward that half's own signal (E2, eq. 5-6)."""
    rng = np.random.default_rng(21)
    n = 4000
    C = rng.uniform(-1, 1, (n, 94)).astype("float32")
    M = rng.normal(size=(n, 8)).astype("float32")
    sic = rng.integers(0, 74, n).astype("int16")
    d = models.Design(C, M, sic, 74)
    sign = np.where(np.arange(n) < n // 2, 1.0, -1.0)
    y = (sign * 0.05 * d.C[:, 0]).astype("float32")
    cfg = {"models": {"huber_quantile": 0.999,
                      "elastic_net": {"loss": "huber", "rho": 0.5, "lambda": [1e-4],
                                      "max_iter": 2000, "tol": 1e-10}},
           "compute": {"device": "cpu"}}
    p0, _, _ = models.elastic_net(d, y, d, y, d, cfg, seed=0)
    wtr = np.where(np.arange(n) < n // 2, 10.0, 1.0).astype("float32")
    p1, _, _ = models.elastic_net(d, y, d, y, d, cfg, seed=0, wtr=wtr)
    pos_signal = 0.05 * d.C[:, 0]
    corr0 = np.corrcoef(p0, pos_signal)[0, 1]
    corr1 = np.corrcoef(p1, pos_signal)[0, 1]
    assert corr1 > corr0 + 0.2


def test_lgb_dataset_forwards_weight(monkeypatch):
    """LightGBM applies ``weight=`` to both grad and hess of a custom objective
    automatically; this only needs to check the weight array is actually forwarded
    to ``lgb.Dataset`` (see models.gbrt's docstring)."""
    import lightgbm as lgb

    captured = {}

    class FakeDataset:
        def __init__(self, *args, **kwargs):
            captured["weight"] = kwargs.get("weight")

    monkeypatch.setattr(lgb, "Dataset", FakeDataset)
    d = models.Design(np.zeros((10, 94), "float32"), np.zeros((10, 8), "float32"),
                      np.zeros(10, "int16"), 74)
    y = np.zeros(10, "float32")
    w = (np.arange(10, dtype="float32") + 1)
    models._lgb_dataset(d, y, weight=w)
    assert np.allclose(captured["weight"], w)


def test_weighted_nn_shifts_fit_toward_upweighted_group():
    rng = np.random.default_rng(22)
    n = 2000
    C = rng.uniform(-1, 1, (n, 94)).astype("float32")
    M = rng.normal(size=(n, 8)).astype("float32")
    sic = rng.integers(0, 74, n).astype("int16")
    dtr = models.Design(C, M, sic, 74)
    sign = np.where(np.arange(n) < n // 2, 1.0, -1.0)
    ytr = (sign * 0.3 * np.maximum(dtr.C[:, 0], 0)).astype("float32")
    kw = dict(hidden=[16], l1=1e-5, lr=1e-2, batch=500, max_epochs=15, patience=5, seed=0)
    net0, _, _ = models._train_net(dtr, ytr, dtr, ytr, **kw, wtr=None)
    wtr = np.where(np.arange(n) < n // 2, 10.0, 1.0).astype("float32")
    net1, _, _ = models._train_net(dtr, ytr, dtr, ytr, **kw, wtr=wtr)
    p0, p1 = models._predict_net(net0, dtr), models._predict_net(net1, dtr)
    pos_signal = 0.3 * np.maximum(dtr.C[:, 0], 0)
    corr0 = np.corrcoef(p0, pos_signal)[0, 1]
    corr1 = np.corrcoef(p1, pos_signal)[0, 1]
    assert corr1 > corr0 + 0.05


# ---------------------------------------------------------------- E3: LP optimization
def test_solve_month_lp_respects_budget_and_cap():
    r = np.array([0.02, -0.01, 0.015, -0.03, 0.005, -0.02])
    c = np.full(6, 0.001)
    w_pre = np.zeros(6)
    cap = 0.4
    w = pipeline._solve_month_lp(r, c, w_pre, lam=1.0, cap=cap)
    assert w[w > 0].sum() == pytest.approx(1.0, abs=1e-6)
    assert w[w < 0].sum() == pytest.approx(-1.0, abs=1e-6)
    assert np.all(np.abs(w) <= cap + 1e-6)


def test_solve_month_lp_prefers_higher_forecast_when_unpenalized():
    """lambda=0: a bang-bang solution putting the cap on the best/worst forecasts
    first, then the remaining budget on the next-best, per leg."""
    r = np.array([5.0, 4.0, 3.0, -3.0, -4.0, -5.0])
    c = np.zeros(6)
    w_pre = np.zeros(6)
    w = pipeline._solve_month_lp(r, c, w_pre, lam=0.0, cap=0.4)
    assert w == pytest.approx([0.4, 0.4, 0.2, -0.2, -0.4, -0.4], abs=1e-6)


def test_solve_month_lp_large_lambda_keeps_prior_weights():
    """A huge turnover penalty should pin the solution at a prior allocation that
    already satisfies the budget/cap constraints, regardless of this month's forecast."""
    w_pre = np.array([0.4, 0.4, 0.2, -0.2, -0.4, -0.4])  # a valid prior allocation
    r = np.array([-5.0, -4.0, -3.0, 3.0, 4.0, 5.0])  # this month's ranking is reversed
    c = np.full(6, 1.0)
    w = pipeline._solve_month_lp(r, c, w_pre, lam=1e6, cap=0.4)
    assert w == pytest.approx(w_pre, abs=1e-4)


def test_drift_signed_matches_turnover_two_stock_example():
    """Same numbers as test_turnover_two_stock_example: long A/B 50/50, A +100%, B 0%
    drifts to 2/3, 1/3; a single-name short leg always renormalizes back to -1."""
    w_prev = {1: 0.5, 2: 0.5, 3: -1.0}
    ret_next = {1: 1.0, 2: 0.0, 3: 0.1}
    out = pipeline._drift_signed(w_prev, ret_next)
    assert out[1] == pytest.approx(2 / 3)
    assert out[2] == pytest.approx(1 / 3)
    assert out[3] == pytest.approx(-1.0)

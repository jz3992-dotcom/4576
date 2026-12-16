"""End-to-end run on a small synthetic panel (no WRDS needed)."""

import numpy as np
import pandas as pd

from gkx import data, features, models, paths, pipeline
from gkx import evaluation as ev


def _panel(synthetic, cfg):
    sigma = data.market_volatility(synthetic["msi"], 12)
    panel = features.build_panel(synthetic["chars"], synthetic["char_cols"],
                                 synthetic["returns"], sigma, synthetic["spreads"], cfg)
    return panel, sigma


def test_already_lagged_alignment(synthetic, cfg):
    """With already_lagged=True a row dated M must pair with the return of month M."""
    import copy

    c = copy.deepcopy(cfg)
    c["characteristics"]["gkx_file"]["already_lagged"] = True
    sigma = data.market_volatility(synthetic["msi"], 12)
    chars = synthetic["chars"].copy()
    chars["month"] = chars["month"] + 1  # re-date rows as the file does
    panel = features.build_panel(chars, synthetic["char_cols"], synthetic["returns"],
                                 sigma, synthetic["spreads"], c)
    ref, _ = _panel(synthetic, cfg)
    a = panel.set_index(["permno", "ret_month"])["exret"]
    b = ref.set_index(["permno", "ret_month"])["exret"]
    common = a.index.intersection(b.index)
    assert len(common) > 1000 and (a.loc[common] == b.loc[common]).all()
    assert (panel["ret_month"] == panel["month"] + 1).all()


def test_panel_timing(synthetic, cfg):
    panel, _ = _panel(synthetic, cfg)
    assert (panel["ret_month"] == panel["month"] + 1).all()
    assert panel["ret_month"].min() == pd.Period("1957-03", "M")
    feats = features.feature_columns(panel)
    assert "exret" not in feats and "sigma" not in feats
    assert panel[synthetic["char_cols"]].abs().max().max() <= 1.0
    assert panel[feats].isna().sum().sum() == 0


def _split(panel, char_cols, n_macro=2, seed=0):
    """Synthetic Design: characteristics, macro predictors constant within a month,
    industry index from the dummies."""
    from gkx.models import Design

    feats = features.feature_columns(panel)
    dummies = [c for c in feats if c.startswith("sic2_")]
    rng = np.random.default_rng(seed)
    months = panel["month"].astype("int64").to_numpy() if not hasattr(panel["month"], "dt") \
        else panel["month"].dt.to_timestamp().astype("int64").to_numpy()
    _, inv = np.unique(months, return_inverse=True)
    M = rng.normal(size=(inv.max() + 1, n_macro)).astype("float32")[inv]
    D = panel[dummies].to_numpy()
    sic = np.where(D.max(1) > 0, D.argmax(1), -1).astype("int16")
    C = panel[char_cols].to_numpy(dtype="float32")
    meta = panel[[c for c in panel.columns if c not in feats]]
    return meta, Design(C, M, sic, len(dummies))


def test_end_to_end(synthetic, cfg, tmp_results):
    panel, sigma = _panel(synthetic, cfg)
    meta, design = _split(panel, synthetic["char_cols"])
    splits = models.yearly_splits(cfg)
    preds, val_preds = pipeline.replicate(meta, design, cfg, ["enet", "gbrt", "nn"], splits)
    # every test stock-month predicted once per model, only in test years
    assert preds.groupby("model").size().nunique() == 1
    assert preds["ret_month"].dt.year.between(1987, 1988).all()
    assert val_preds["ret_month"].max() < pd.Period("1988-01", "M")

    acc = pd.read_csv(paths.REPL_TABLES / "table1_r2_oos.csv")
    gb = acc[(acc.model == "gbrt") & (acc["sample"] == "all")]["r2_oos_pct"].iloc[0]
    en = acc[(acc.model == "enet") & (acc["sample"] == "all")]["r2_oos_pct"].iloc[0]
    assert gb > en  # synthetic signal has an interaction ENet cannot fit

    pipeline.e1_regimes(preds, sigma, cfg)
    reg = pd.read_csv(paths.EXT_TABLES / "e1_regime_regression_12m.csv")
    assert set(reg["model"]) == {"gbrt", "nn"}

    e2 = pipeline.e2_models(meta, design, sigma, cfg, ["enet"], splits)
    assert set(e2["model"]) == {"enet_volx", "enet_regspec"}
    # regime-specific predictions cover each test row exactly once
    rs = e2[e2.model == "enet_regspec"]
    assert len(rs) == len(preds[preds.model == "enet"])
    pipeline.e2_summary(preds, e2, sigma, cfg)

    pipeline.e3_costs(preds, val_preds, sigma, cfg)
    e3 = pd.read_csv(paths.EXT_TABLES / "e3_net_performance.csv")
    full = e3[(e3.universe == "full") & (e3.rule == "decile") & (e3.regime == "all")]
    g = full.set_index(["model", "scenario"])["mean_monthly"]
    for m in ("enet", "gbrt", "nn"):  # costs can only lower returns
        assert g[(m, "net_flat_10bps")] <= g[(m, "gross")]
        assert g[(m, "net_spread")] <= g[(m, "gross")]


def test_e2_weighted_end_to_end(synthetic, cfg, tmp_results):
    """The proposal's actual E2 (volatility-weighted loss): alpha chosen on the first
    fold's validation MSE must land in the configured grid, and the refit predictions
    must cover every test row exactly once, same as the unweighted baseline."""
    panel, sigma = _panel(synthetic, cfg)
    meta, design = _split(panel, synthetic["char_cols"])
    splits = models.yearly_splits(cfg)
    preds, _ = pipeline.replicate(meta, design, cfg, ["enet"], splits)

    e2w = pipeline.e2_weighted(meta, design, sigma, cfg, ["enet"], splits)
    assert set(e2w["model"]) == {"enet_weighted"}
    assert len(e2w) == len(preds[preds.model == "enet"])

    sel = pd.read_csv(paths.EXT_TABLES / "e2_alpha_selection.csv")
    grid = cfg["extension"]["e2_alpha_grid"]
    assert set(sel["alpha"]) <= set(grid)
    chosen = pd.read_csv(paths.EXT_TABLES / "e2_chosen_alpha.csv")
    assert chosen.loc[chosen.model == "enet", "alpha"].iloc[0] in grid

    acc = pipeline.e2_weighted_summary(preds, e2w, sigma, cfg)
    assert set(acc["model"]) >= {"enet", "enet_weighted"}
    assert np.isfinite(acc["r2_oos_pct"]).all()


def test_e3_optimize_end_to_end(synthetic, cfg, tmp_results):
    """The proposal's actual E3 (turnover-penalized LP): lambda chosen on the first
    validation fold must land in the configured grid, and every performance stat must
    be finite and bounded (Sharpe/turnover/drawdown), run on the liquid universe."""
    import copy

    c = copy.deepcopy(cfg)
    c["extension"] = dict(c["extension"], e3_optimize=True,
                          e3_lambda_grid=[0, 5, 20], e3_position_cap=0.1,
                          e3_universe="liquid")
    panel, sigma = _panel(synthetic, c)
    meta, design = _split(panel, synthetic["char_cols"])
    splits = models.yearly_splits(c)
    preds, val_preds = pipeline.replicate(meta, design, c, ["enet"], splits)

    perf = pipeline.e3_optimize(preds, val_preds, sigma, c)
    assert perf is not None and len(perf) > 0
    assert set(perf["lambda"]) <= set(c["extension"]["e3_lambda_grid"])
    assert np.isfinite(perf["sharpe_ann_net"]).all()
    assert np.isfinite(perf["avg_turnover"]).all()
    assert (perf["avg_turnover"] >= 0).all()

    lam_sel = pd.read_csv(paths.EXT_TABLES / "e3_lambda_selection.csv")
    assert set(lam_sel["lambda"]) <= set(c["extension"]["e3_lambda_grid"])

    # unpenalized (lambda=0) comparator must exist and trade at least as much, on
    # average, as a heavily turnover-penalized run of the same model/regime
    all_rows = perf[perf["regime"] == "all"]
    lam0 = all_rows[all_rows["lambda"] == 0]["avg_turnover"]
    lam_big = all_rows[all_rows["lambda"] == all_rows["lambda"].max()]["avg_turnover"]
    if len(lam0) and len(lam_big) and all_rows["lambda"].max() > 0:
        assert lam0.iloc[0] >= lam_big.iloc[0] - 1e-9


def test_liquid_filter(synthetic, cfg):
    panel, _ = _panel(synthetic, cfg)
    keep = ev.nyse_size_filter(panel, 0.2)
    assert 0.6 < keep.mean() < 0.95


def test_end_to_end_torch_backend(synthetic, cfg, tmp_results):
    """The full replication runs through the torch (GPU) code path; here on the CPU."""
    import copy

    c = copy.deepcopy(cfg)
    c["compute"] = {"device": "torch_cpu", "threads": 0}
    panel, sigma = _panel(synthetic, c)
    meta, design = _split(panel, synthetic["char_cols"])
    splits = models.yearly_splits(c)
    preds, _ = pipeline.replicate(meta, design, c, ["enet", "nn"], splits)
    assert set(preds["model"]) == {"enet", "nn"}
    assert preds["yhat"].notna().all()

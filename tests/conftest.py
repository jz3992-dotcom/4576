"""Synthetic data so the pipeline can be tested without WRDS."""

import copy

import numpy as np
import pandas as pd
import pytest

from gkx import paths
from gkx.config import load_config


@pytest.fixture
def cfg():
    c = copy.deepcopy(load_config())
    c["splits"]["test"] = ["1987-01", "1988-12"]
    c["sample"]["end"] = "1988-12"
    c["models"]["elastic_net"].update(**{"lambda": [1e-3, 1e-4], "max_iter": 300,
                                         "tol": 1e-8})
    c["models"]["gbrt"].update(max_depth=[2], learning_rate=[0.1], max_trees=50)
    c["models"]["nn"].update(l1=[1e-5], learning_rate=[1e-2], max_epochs=3, patience=2,
                             n_ensemble=1, batch_size=2000)
    c["evaluation"]["size_subsamples"] = 30
    c["characteristics"]["gkx_file"]["already_lagged"] = False  # synthetic chars dated at t
    c["portfolio"]["smoothing_lambda"] = [0.5, 1.0]
    return c


@pytest.fixture
def tmp_results(tmp_path, monkeypatch):
    for name in ("RESULTS", "REPL_TABLES", "REPL_FIGURES", "EXT_TABLES", "EXT_FIGURES",
                 "PREDICTIONS", "LOGS"):
        rel = getattr(paths, name).relative_to(paths.ROOT)
        monkeypatch.setattr(paths, name, tmp_path / rel)
    paths.ensure_dirs()
    return tmp_path


@pytest.fixture
def synthetic(cfg):
    """Characteristics, returns, and market vol with a known nonlinear signal."""
    rng = np.random.default_rng(0)
    months = pd.period_range("1957-02", "1988-12", freq="M")
    n_stocks, n_chars = 120, 6
    permnos = np.arange(10001, 10001 + n_stocks)
    idx = pd.MultiIndex.from_product([permnos, months], names=["permno", "month"])
    chars = pd.DataFrame(rng.normal(size=(len(idx), n_chars)), index=idx,
                         columns=[f"c{k}" for k in range(n_chars)]).reset_index()
    chars.loc[rng.random(len(chars)) < 0.05, "c3"] = np.nan  # some missing values
    chars["sic2"] = (chars["permno"] % 5) + 10
    char_cols = [f"c{k}" for k in range(n_chars)]

    # market vol with a high-vol episode; next-month return depends on c0 and c1*c2
    mkt_months = pd.period_range("1954-01", "1988-12", freq="M")
    vol = np.where((mkt_months.year >= 1985) & (mkt_months.year <= 1986), 0.08, 0.03)
    msi = pd.DataFrame({"date": mkt_months.to_timestamp(how="end"),
                        "vwretd": rng.normal(0.005, vol)})

    signal = 0.01 * np.tanh(chars["c0"]) + 0.01 * chars["c1"] * chars["c2"]
    ret = chars[["permno", "month"]].copy()
    ret["month"] = ret["month"] + 1
    ret["exret"] = signal.to_numpy() + rng.normal(0, 0.08, len(ret))
    ret["ret_total"] = ret["exret"] + 0.004
    ret["me"] = np.exp(rng.normal(5, 1.5, len(ret)))
    ret["exchcd"] = np.where(ret["permno"] % 2 == 0, 1, 3)
    # returns also need month-t rows for me/exchcd: shift covers months 1957-03..1989-01
    ret = ret[ret["month"] <= months[-1]]

    spreads = chars[["permno", "month"]].copy()
    spreads["spread"] = np.abs(rng.normal(0.004, 0.002, len(spreads)))
    return {"chars": chars, "char_cols": char_cols, "returns": ret, "msi": msi,
            "spreads": spreads}

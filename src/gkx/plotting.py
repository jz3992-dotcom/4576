"""Figures. Every function saves to the path it is given and returns the figure."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return fig


def volatility_regimes(sigma: pd.Series, regimes: pd.DataFrame, path):
    """sigma_t with high-volatility test months shaded. regimes: month, high, vol_cutoff."""
    fig, ax = plt.subplots(figsize=(9, 3.2))
    s = sigma.dropna()
    ax.plot(s.index.to_timestamp(), s.values, lw=1, color="black", label=r"$\sigma_t$ (annualized)")
    r = regimes.drop_duplicates("month").set_index("month").sort_index()
    ax.step(r.index.to_timestamp(), r["vol_cutoff"], where="post", lw=1, ls="--",
            color="gray", label="cutoff (pre-test median)")
    for m in r.index[r["high"] == 1]:
        ax.axvspan(m.to_timestamp(), (m + 1).to_timestamp(), color="tab:red", alpha=0.15, lw=0)
    ax.set_ylabel("volatility")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def cumulative_returns(series: dict[str, pd.Series], path, title: str = ""):
    """Cumulative log wealth of monthly returns, one line per series."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(8, 3.5))
    for name, r in series.items():
        r = r.dropna()
        ax.plot(r.index.to_timestamp(), np.log1p(r).cumsum(), lw=1.2, label=name)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_ylabel("cumulative log return")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)

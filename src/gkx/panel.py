"""Memory-lean access to the analysis panel.

The panel parquet holds meta columns plus 168 features. For modeling we keep
  * ``meta``: a small DataFrame (permno, month, ret_month, exret, ret_next, me, exchcd,
    spread, sigma), and
  * ``X``: one float32 matrix (rows aligned with ``meta``) memory-mapped from
    data/processed/X.npy, so a fold copies only the rows it needs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from gkx import paths
from gkx.config import get_logger

log = get_logger("panel")

from gkx.data import MACRO_COLS  # noqa: E402

META_COLS = ["permno", "month", "ret_month", "exret", "ret_next", "me", "exchcd", "spread",
             "sigma"] + MACRO_COLS


def feature_names(panel_path=None) -> list[str]:
    panel_path = panel_path or paths.PROCESSED / "panel.parquet"
    names = pq.ParquetFile(panel_path).schema.names
    return [c for c in names if c not in META_COLS]


def build_matrix(panel_path=None, out_path=None, chunk_groups: int = 4) -> None:
    """One-off: write the feature columns of the panel to a float32 .npy (row-major)."""
    panel_path = panel_path or paths.PROCESSED / "panel.parquet"
    out_path = out_path or paths.PROCESSED / "X.npy"
    feats = feature_names(panel_path)
    pf = pq.ParquetFile(panel_path)
    n = pf.metadata.num_rows
    X = np.lib.format.open_memmap(out_path, mode="w+", dtype="float32", shape=(n, len(feats)))
    i = 0
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=feats)
        for k, c in enumerate(feats):
            X[i:i + len(t), k] = t.column(c).to_numpy()
        i += len(t)
    X.flush()
    del X
    pd.Series(feats, name="feature").to_csv(out_path.with_suffix(".cols.csv"), index=False)
    log.info("feature matrix: %d x %d -> %s", n, len(feats), out_path)


def load(panel_path=None, x_path=None):
    """Return (meta DataFrame, X memmap, feature names)."""
    panel_path = panel_path or paths.PROCESSED / "panel.parquet"
    x_path = x_path or paths.PROCESSED / "X.npy"
    if not x_path.exists():
        build_matrix(panel_path, x_path)
    meta = pq.read_table(panel_path, columns=META_COLS).to_pandas()
    for c in ("month", "ret_month"):
        meta[c] = pd.to_datetime(meta[c]).dt.to_period("M")
    X = np.load(x_path, mmap_mode="r")
    feats = pd.read_csv(x_path.with_suffix(".cols.csv"))["feature"].tolist()
    assert X.shape == (len(meta), len(feats))
    return meta, X, feats


def load_design(panel_path=None, x_path=None):
    """Return (meta, Design, char_cols). The Design holds the 94 characteristics (memmap
    view), the 8 macro predictors of each row's month and the industry index; the 920
    GKX covariates are generated from these in batches."""
    from gkx.models import Design

    meta, X, feats = load(panel_path, x_path)
    char_cols = pd.read_csv(paths.PROCESSED / "char_cols.csv")["characteristic"].tolist()
    assert feats[:len(char_cols)] == char_cols, "X.npy must start with the 94 characteristics"
    dummy_cols = [c for c in feats if c.startswith("sic2_")]
    sic_path = (x_path or paths.PROCESSED / "X.npy").with_name("sic_idx.npy")
    if not sic_path.exists():
        lo = feats.index(dummy_cols[0])
        sic = np.full(X.shape[0], -1, np.int16)
        for a in range(0, X.shape[0], 500_000):
            D = np.asarray(X[a:a + 500_000, lo:lo + len(dummy_cols)])
            has = D.max(1) > 0
            sic[a:a + len(D)][has] = D[has].argmax(1)
        np.save(sic_path, sic)
    sic = np.load(sic_path)
    C = X[:, :len(char_cols)]
    M = meta[MACRO_COLS].to_numpy(dtype=np.float32)
    log.info("design: %d rows, %d characteristics, %d macro, %d industries -> %d covariates",
             len(meta), len(char_cols), M.shape[1], len(dummy_cols),
             len(char_cols) * (M.shape[1] + 1) + len(dummy_cols))
    return meta, Design(C, M, sic, len(dummy_cols)), char_cols

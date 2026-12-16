"""Config loading and logging setup."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import yaml

from gkx import paths


def load_config(path: str | Path = paths.CONFIGS / "config.yaml") -> dict:
    with open(paths.resolve(path)) as f:
        cfg = yaml.safe_load(f)
    np.random.seed(cfg["seed"])
    return cfg


def get_logger(name: str) -> logging.Logger:
    paths.ensure_dirs()
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        fh = logging.FileHandler(paths.LOGS / f"{name}.log")
        fh.setFormatter(fmt)
        logger.addHandler(sh)
        logger.addHandler(fh)
    return logger

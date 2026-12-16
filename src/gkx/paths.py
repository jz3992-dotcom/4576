"""Project-relative paths. No absolute paths anywhere else in the code."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"

RESULTS = ROOT / "results"
REPL_TABLES = RESULTS / "replication" / "tables"
REPL_FIGURES = RESULTS / "replication" / "figures"
EXT_TABLES = RESULTS / "extension" / "tables"
EXT_FIGURES = RESULTS / "extension" / "figures"

PREDICTIONS = RESULTS / "predictions"
LOGS = RESULTS / "logs"


def resolve(path: str | Path) -> Path:
    """Resolve a path from the config relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def ensure_dirs() -> None:
    for d in (RAW, INTERIM, PROCESSED, REPL_TABLES, REPL_FIGURES, EXT_TABLES, EXT_FIGURES,
              PREDICTIONS, LOGS):
        d.mkdir(parents=True, exist_ok=True)

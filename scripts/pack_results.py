"""Zip everything the runs produced, to send back: results_<date>.zip in the repo root.

Includes predictions (with per-fold checkpoints), tuning logs, tables, figures and logs.
No raw or processed data is included.

    python scripts/pack_results.py
"""

import datetime as dt
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / f"results_{dt.datetime.now():%Y%m%d_%H%M}.zip"
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((ROOT / "results").rglob("*")):
        if f.is_file() and f.name != ".gitkeep":
            z.write(f, f.relative_to(ROOT))
            n += 1
print(f"{n} files -> {out} ({out.stat().st_size / 1e6:.1f} MB)")

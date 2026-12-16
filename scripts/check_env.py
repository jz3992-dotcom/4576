"""Check the machine before the long run: Python packages, GPU, cores, memory, input files.

    python scripts/check_env.py

Prints OK / PROBLEM for each item and exits with code 1 if anything blocks the run.
"""

import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
problems = []


def ok(msg):
    print(f"  OK       {msg}")


def bad(msg):
    print(f"  PROBLEM  {msg}")
    problems.append(msg)


print("System")
print(f"  {platform.platform()} | Python {sys.version.split()[0]} | {os.cpu_count()} logical cores")
try:
    import psutil

    ram = psutil.virtual_memory().total / 1e9
    (ok if ram >= 30 else bad)(f"RAM {ram:.0f} GB (need about 32 GB or more for GBRT+H)")
except ImportError:
    print("  (install psutil to check RAM)")

print("Packages")
for name in ("numpy", "pandas", "pyarrow", "lightgbm", "torch", "yaml", "statsmodels"):
    try:
        mod = __import__(name)
        ok(f"{name} {getattr(mod, '__version__', '')}")
    except ImportError:
        bad(f"{name} not installed (pip install -e .)")
try:
    import gkx  # noqa: F401

    ok("gkx package importable")
except ImportError:
    bad("gkx not installed: run `pip install -e .` in the repository root")

print("GPU")
try:
    import torch

    if not torch.cuda.is_available():
        bad(f"torch {torch.__version__} sees no CUDA GPU (CPU-only build?). Reinstall with "
            "pip install torch --index-url https://download.pytorch.org/whl/cu128")
    else:
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        ok(f"{name}, compute capability {cap[0]}.{cap[1]}, {vram:.0f} GB, "
           f"torch {torch.__version__}, CUDA {torch.version.cuda}")
        arch = f"sm_{cap[0]}{cap[1]}"
        if arch not in torch.cuda.get_arch_list():
            bad(f"this torch build has no kernels for {arch} (RTX 50xx needs a cu128 build, "
                "torch >= 2.7)")
        else:
            x = torch.randn(4096, 920, device="cuda")
            y = (x @ torch.randn(920, 32, device="cuda")).sum().item()
            ok(f"GPU matmul test ran ({y:.1f})")
except ImportError:
    pass

print("Input files")
raw, proc = ROOT / "data" / "raw", ROOT / "data" / "processed"
need_proc = ["panel.parquet", "X.npy", "X.cols.csv", "char_cols.csv", "sigma_12m.parquet",
             "sigma_6m.parquet"]
have_proc = all((proc / f).exists() for f in need_proc)
if have_proc:
    ok("data/processed complete: step 02 can be skipped")
else:
    print("  data/processed incomplete -> step 02 must run; checking data/raw:")
    for f in ("goyal_monthly.csv", "ff_monthly.csv"):
        (ok if (raw / f).exists() else bad)(f"data/raw/{f}")
    if (raw / "datashare.parquet").exists() or (raw / "datashare.csv").exists():
        ok("data/raw/datashare (csv or parquet)")
    else:
        bad("data/raw/datashare.csv missing")
    if (raw / "crsp_msf_web.csv.gz").exists() or (raw / "crsp_msf.parquet").exists():
        ok("data/raw CRSP monthly file")
    else:
        bad("data/raw/crsp_msf_web.csv.gz (or crsp_msf.parquet) missing")

print()
if problems:
    print(f"{len(problems)} problem(s). Fix them before running.")
    sys.exit(1)
print("All checks passed.")

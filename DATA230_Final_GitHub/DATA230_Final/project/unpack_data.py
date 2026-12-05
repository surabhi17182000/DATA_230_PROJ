"""Unpack the two large data files.

GitHub's web upload accepts files up to 25 MB, so rent_dashboard_data.csv (60 MB) and
rent_model_ready.csv (59 MB) are stored compressed as .csv.gz. Run this once before
starting the apps or the ML notebook:

    python unpack_data.py
"""
import gzip
import shutil
from pathlib import Path

HERE = Path(__file__).parent

for gz in sorted(HERE.glob("*.csv.gz")):
    out = gz.with_suffix("")  # rent_dashboard_data.csv.gz -> rent_dashboard_data.csv
    if out.exists():
        print(f"{out.name} already exists, skipped")
        continue
    with gzip.open(gz, "rb") as src, open(out, "wb") as dst:
        shutil.copyfileobj(src, dst)
    print(f"Unpacked {out.name}")

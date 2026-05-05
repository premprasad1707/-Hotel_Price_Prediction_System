"""
Hotel Booking Demand (N. António et al.) — same schema as the popular Kaggle dataset.

- If Kaggle API credentials are configured (~/.kaggle/kaggle.json or KAGGLE_USERNAME + KAGGLE_KEY),
  downloads from: jessemostipak/hotel-booking-demand
- Otherwise downloads the TidyTuesday mirror (identical columns including `adr`).

Run from repo root:  uv run python scripts/fetch_hotel_booking_data.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
KAGGLE_DATASET = "jessemostipak/hotel-booking-demand"
TIDYTUESDAY_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "master/data/2020/2020-02-11/hotels.csv"
)


def _kaggle_configured() -> bool:
    home = Path.home()
    if (home / ".kaggle" / "kaggle.json").is_file():
        return True
    return bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))


def download_from_kaggle() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "kaggle",
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET,
        "-p",
        str(RAW),
        "--unzip",
        "--force",
    ]
    print(f"[INFO] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    csvs = sorted(RAW.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV found in {RAW} after Kaggle unzip.")
    print(f"[SUCCESS] Kaggle data ready ({len(csvs)} CSV file(s) in {RAW}).")


def download_fallback() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / "hotels.csv"
    for p in RAW.glob("*.csv"):
        p.unlink()
    print(f"[INFO] Downloading mirror dataset to {dest} ...")
    urllib.request.urlretrieve(TIDYTUESDAY_URL, dest)
    print(f"[SUCCESS] Saved {dest} ({dest.stat().st_size // 1024} KiB)")
    print(
        "[NOTE] For Kaggle downloads instead, create API credentials: "
        "https://www.kaggle.com/docs/api then re-run this script."
    )


def main() -> None:
    os.chdir(ROOT)
    if _kaggle_configured():
        try:
            download_from_kaggle()
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"[WARN] Kaggle download failed ({e!r}). Using public mirror.")
            download_fallback()
    else:
        print("[INFO] Kaggle credentials not found; using public TidyTuesday mirror (same schema).")
        download_fallback()


if __name__ == "__main__":
    main()

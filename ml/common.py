"""Shared settings for the forecast-correction ML pipeline."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ML_DATA = ROOT / "data" / "ml"
RAW_FMI = ML_DATA / "raw" / "fmi"
RAW_FC = ML_DATA / "raw" / "forecasts"
STATIONS = ML_DATA / "stations.parquet"
DATASET = ML_DATA / "dataset.parquet"
MODEL_DIR = ROOT / "data" / "models" / "correction"
REPORT_DIR = ROOT / "docs" / "ml"

# Period: MET Nordic archive starts 2022-11-15; we use 3.5 years.
PERIOD_START = dt.date(2023, 6, 1)
PERIOD_END = dt.date(2026, 11, 30)
# The most recent 12 months are never used for training: they are the test year.
TEST_START = dt.date(2025, 12, 1)

UA = {"User-Agent": "hikesafe/0.1 (university project)"}

for d in (RAW_FMI, RAW_FC, MODEL_DIR, REPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)


def write_parquet_atomic(df, path: Path) -> None:
    """Write to a temporary file, then rename: an interrupted run never leaves a broken file."""
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def read_parquets(folder: Path):
    """Concatenate every complete parquet in a folder (skips files still being written)."""
    import pandas as pd

    frames = []
    for p in sorted(folder.glob("*.parquet")):
        try:
            frames.append(pd.read_parquet(p))
        except Exception:  # noqa: BLE001 - a partial file from a running download
            print(f"skipping unreadable {p.name}")
    return pd.concat(frames, ignore_index=True)

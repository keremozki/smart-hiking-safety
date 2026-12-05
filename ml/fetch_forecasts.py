"""Download archived MET Nordic forecasts for the training stations from Open-Meteo.

Usage:  uv run --group ml python ml/fetch_forecasts.py

Requests the same model the app uses (metno_seamless), at each station's coordinates and
terrain-model elevation, so the training forecasts match what the app sees.
Paced well under Open-Meteo's free limits; already downloaded chunks are skipped.
"""

from __future__ import annotations

import datetime as dt
import sys
import time

import httpx
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import PERIOD_END, PERIOD_START, RAW_FC, STATIONS, UA, write_parquet_atomic  # noqa: E402

from hikesafe.engine.correction.features import FORECAST_VARS  # noqa: E402

URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
BATCH = 5  # stations per request
# Open-Meteo counts each location x each 2 weeks as a call; a request here is ~130 calls.
# 100 s between requests keeps us under the free 5,000 calls/hour.
PAUSE_S = 100


def year_chunks(a: dt.date, b: dt.date):
    s = a
    while s <= b:
        e = min(dt.date(s.year, 12, 31), b)
        yield s, e
        s = e + dt.timedelta(days=1)


def main() -> None:
    st = pd.read_parquet(STATIONS)
    with httpx.Client(headers=UA, timeout=300) as client:
        for i in range(0, len(st), BATCH):
            group = st.iloc[i : i + BATCH]
            for a, b in year_chunks(PERIOD_START, PERIOD_END):
                out = RAW_FC / f"b{i // BATCH:02d}_{a:%Y%m%d}.parquet"
                if out.exists():
                    continue
                params = {
                    "latitude": ",".join(f"{x:.5f}" for x in group["lat"]),
                    "longitude": ",".join(f"{x:.5f}" for x in group["lon"]),
                    "elevation": ",".join(f"{x:.0f}" for x in group["ele"]),
                    "start_date": a.isoformat(),
                    "end_date": b.isoformat(),
                    "hourly": ",".join(FORECAST_VARS),
                    "models": "metno_seamless",
                    "wind_speed_unit": "ms",
                    "timeformat": "unixtime",
                }
                for attempt in range(6):
                    r = client.get(URL, params=params)
                    if r.status_code == 200:
                        break
                    wait = 600 if r.status_code == 429 else 60 * (attempt + 1)
                    print(f"  HTTP {r.status_code}: {r.text[:200]}; waiting {wait} s", flush=True)
                    time.sleep(wait)
                else:
                    raise RuntimeError("Open-Meteo kept refusing; stopping.")
                data = r.json()
                data = data if isinstance(data, list) else [data]
                frames = []
                for (_, s), item in zip(group.iterrows(), data, strict=True):
                    h = item["hourly"]
                    df = pd.DataFrame({"time": h["time"], **{v: h.get(v) for v in FORECAST_VARS}})
                    df["fmisid"] = s["fmisid"]
                    frames.append(df)
                write_parquet_atomic(pd.concat(frames, ignore_index=True), out)
                print(f"batch {i // BATCH} {a}..{b}: ok", flush=True)
                time.sleep(PAUSE_S)


if __name__ == "__main__":
    main()

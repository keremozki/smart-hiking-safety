"""Pick training stations and describe their terrain.

Usage:  uv run --group ml python ml/select_stations.py

Keeps stations with at least 70% hourly gust coverage over the period, then takes every
Lapland station (lat >= 66) plus a spread of the others, up to MAX_STATIONS. Terrain features
come from the same elevation model the app uses (Copernicus GLO-90 via Open-Meteo).
"""

from __future__ import annotations

import sys
import time

import httpx
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import RAW_FMI, STATIONS, UA, read_parquets  # noqa: E402

from hikesafe.engine.correction.features import ring_points, terrain_from_rings  # noqa: E402

MAX_STATIONS = 60
MIN_COVERAGE = 0.70


def elevations(coords: list[tuple[float, float]], client: httpx.Client) -> list[float | None]:
    """Open-Meteo counts each location as one call (limit 600/min), so batches are paced."""
    out: list[float | None] = []
    for i in range(0, len(coords), 100):
        batch = coords[i : i + 100]
        params = {
            "latitude": ",".join(f"{a:.5f}" for a, _ in batch),
            "longitude": ",".join(f"{b:.5f}" for _, b in batch),
        }
        for _attempt in range(6):
            r = client.get("https://api.open-meteo.com/v1/elevation", params=params, timeout=60)
            if r.status_code == 429:
                print("  rate limited; waiting 65 s", flush=True)
                time.sleep(65)
                continue
            r.raise_for_status()
            break
        out += r.json()["elevation"]
        time.sleep(12)
    return out


def main() -> None:
    obs = read_parquets(RAW_FMI)
    hours = obs["time"].nunique()
    cov = (
        obs.groupby(["fmisid", "station", "lat", "lon"])["wg_obs"]
        .apply(lambda s: s.notna().sum() / hours)
        .reset_index(name="coverage")
    )
    cov = cov[cov["coverage"] >= MIN_COVERAGE].sort_values("lat", ascending=False)
    lapland = cov[cov["lat"] >= 66.0]
    rest = cov[cov["lat"] < 66.0]
    n_rest = max(0, MAX_STATIONS - len(lapland))
    # Evenly spread over latitude for the rest of Finland.
    idx = np.linspace(0, len(rest) - 1, num=min(n_rest, len(rest))).round().astype(int)
    chosen = (
        pd.concat([lapland, rest.iloc[np.unique(idx)]]).head(MAX_STATIONS).reset_index(drop=True)
    )
    print(
        f"{len(cov)} stations with >= {MIN_COVERAGE:.0%} gust coverage; chose {len(chosen)} "
        f"({len(lapland)} in Lapland)"
    )

    with httpx.Client(headers=UA) as client:
        site_ele = elevations(list(zip(chosen["lat"], chosen["lon"], strict=True)), client)
        rings = [ring_points(a, b) for a, b in zip(chosen["lat"], chosen["lon"], strict=True)]
        flat = [p for r in rings for p in r]
        ring_ele = elevations(flat, client)
    per = len(rings[0])
    rows = []
    for i, st in chosen.iterrows():
        terr = terrain_from_rings(st["lat"], site_ele[i], ring_ele[i * per : (i + 1) * per])
        rows.append({**st.to_dict(), **terr})
    df = pd.DataFrame(rows)
    df.to_parquet(STATIONS, index=False)
    cols = ["station", "lat", "ele", "rel_1km", "rel_3km", "above_treeline", "coverage"]
    print(df.sort_values("rel_1km", ascending=False)[cols].head(12).to_string(index=False))


if __name__ == "__main__":
    main()

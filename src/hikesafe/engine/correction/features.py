"""Features for the forecast-correction model.

One module, used by BOTH the training pipeline (ml/) and the live app, so the model always sees
features computed exactly the same way.

The model never sees station names or ids: only the forecast itself, the time, and the kind of
place (terrain). That is what lets it correct forecasts for fell tops with no weather station.
"""

from __future__ import annotations

import math

import numpy as np

from hikesafe.engine import config

RING_RADII_M = (1000.0, 3000.0)
RING_BEARINGS = 8

FORECAST_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "precipitation",
    "wind_speed_10m",
    "wind_gusts_10m",
    "snow_depth",
]

FEATURE_NAMES = [
    "fc_t",
    "fc_rh",
    "fc_cloud",
    "fc_precip",
    "fc_ws",
    "fc_wg",
    "fc_gust_factor",
    "fc_snow",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    "lat",
    "ele",
    "rel_1km",
    "rel_3km",
    "rugged_3km",
    "above_treeline",
]

# Targets: observed minus forecast, per variable.
TARGETS = {"wind_gusts_10m": "wg", "wind_speed_10m": "ws", "temperature_2m": "t"}


def ring_points(lat: float, lon: float) -> list[tuple[float, float]]:
    """Points on circles around a site, for terrain features from the elevation model."""
    out = []
    for r in RING_RADII_M:
        for k in range(RING_BEARINGS):
            b = 2 * math.pi * k / RING_BEARINGS
            dlat = (r * math.cos(b)) / 111_195.0
            dlon = (r * math.sin(b)) / (111_195.0 * math.cos(math.radians(lat)))
            out.append((lat + dlat, lon + dlon))
    return out


def terrain_from_rings(lat: float, ele: float, ring_eles: list[float | None]) -> dict[str, float]:
    """Terrain description from the site elevation and its ring elevations (same order as ring_points)."""
    n = RING_BEARINGS
    r1 = np.array([np.nan if e is None else e for e in ring_eles[:n]], dtype=float)
    r3 = np.array([np.nan if e is None else e for e in ring_eles[n : 2 * n]], dtype=float)
    return {
        "lat": lat,
        "ele": ele,
        "rel_1km": float(ele - np.nanmean(r1)) if np.isfinite(r1).any() else 0.0,
        "rel_3km": float(ele - np.nanmean(r3)) if np.isfinite(r3).any() else 0.0,
        "rugged_3km": float(np.nanmax(r3) - np.nanmin(r3)) if np.isfinite(r3).any() else 0.0,
        "above_treeline": float(ele >= config.treeline_m(lat)),
    }


def build_matrix(
    fc: dict[str, np.ndarray],
    times: np.ndarray,
    terrain: dict[str, float],
    utc_offset_s: int = 7200,
) -> np.ndarray:
    """Feature matrix (hours, len(FEATURE_NAMES)) for ONE site.

    `fc` holds 1-D hourly arrays of FORECAST_VARS (missing variables become NaN; LightGBM
    handles NaN natively). `times` are unix seconds.
    """
    n = times.size

    def get(name: str) -> np.ndarray:
        v = fc.get(name)
        return np.full(n, np.nan) if v is None else np.asarray(v, dtype=float)

    ws, wg = get("wind_speed_10m"), get("wind_gusts_10m")
    with np.errstate(divide="ignore", invalid="ignore"):
        gust_factor = np.where(ws > 0.5, wg / ws, np.nan)
    local = times + utc_offset_s
    hour = (local % 86400) / 3600.0
    doy = ((local // 86400) % 365.25) / 365.25
    cols = [
        get("temperature_2m"),
        get("relative_humidity_2m"),
        get("cloud_cover"),
        get("precipitation"),
        ws,
        wg,
        gust_factor,
        get("snow_depth"),
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * doy),
        np.cos(2 * np.pi * doy),
        *(
            np.full(n, terrain[k])
            for k in ("lat", "ele", "rel_1km", "rel_3km", "rugged_3km", "above_treeline")
        ),
    ]
    return np.column_stack(cols)

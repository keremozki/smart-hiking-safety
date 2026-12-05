"""Open-Meteo clients: forecast (deterministic), ensemble, elevation, geocoding.

All data: Open-Meteo (CC BY 4.0). Elevation: Copernicus GLO-90. Geocoding: GeoNames.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np

from hikesafe.engine.weather.fetcher import Fetcher

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"

# metno_seamless = MET Norway Nordic (1 km, ~2.5 days) blended into ECMWF for longer range.
DETERMINISTIC_MODEL = "metno_seamless"
ENSEMBLE_MODEL = "ecmwf_ifs025"  # 51 versions (control + 50 members), 15 days
MAX_FORECAST_DAYS = 15

DET_VARS = [
    "temperature_2m",
    "apparent_temperature",
    "wind_speed_10m",
    "wind_gusts_10m",
    "precipitation",
    "snowfall",
    "snow_depth",
    "visibility",
    "cape",
    "weather_code",
    "freezing_level_height",
    "relative_humidity_2m",
    "cloud_cover",
]
ENS_VARS = [
    "temperature_2m",
    "wind_speed_10m",
    "wind_gusts_10m",
    "precipitation",
    "snowfall",
    "visibility",
    "cape",
    "weather_code",
]


@dataclass
class Location:
    lat: float
    lon: float
    ele: float


@dataclass
class PointForecast:
    """Deterministic hourly forecast for one location."""

    loc: Location
    times: np.ndarray  # int64 unix seconds, hourly
    vars: dict[str, np.ndarray]  # float64, NaN where the API returned null
    utc_offset_s: int
    timezone: str
    model: str
    fetched_at: float
    sunrise: list[int] = field(default_factory=list)
    sunset: list[int] = field(default_factory=list)

    def get(self, name: str) -> np.ndarray:
        return self.vars.get(name, np.full(self.times.shape, np.nan))


@dataclass
class PointEnsemble:
    """Ensemble hourly forecast for one location: arrays shaped (members, hours)."""

    loc: Location
    times: np.ndarray
    vars: dict[str, np.ndarray]
    model: str
    fetched_at: float

    @property
    def n_members(self) -> int:
        any_var = next(iter(self.vars.values()))
        return any_var.shape[0]

    def get(self, name: str) -> np.ndarray:
        if name in self.vars:
            return self.vars[name]
        return np.full((self.n_members, self.times.size), np.nan)


def _arr(values: list) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def _as_list(data) -> list[dict]:
    return data if isinstance(data, list) else [data]


def _date_range(start: dt.date, days: int, today: dt.date) -> tuple[str, str]:
    """Clamp the requested range to what the forecast can cover (today .. today+15)."""
    first = max(start, today)
    last = min(start + dt.timedelta(days=days), today + dt.timedelta(days=MAX_FORECAST_DAYS - 1))
    if last < first:
        raise ValueError("The requested start date is beyond the forecast range (15 days).")
    return first.isoformat(), last.isoformat()


class OpenMeteo:
    def __init__(self, fetcher: Fetcher) -> None:
        self.fetcher = fetcher

    def forecast(
        self, locs: list[Location], start: dt.date, days: int, today: dt.date
    ) -> list[PointForecast]:
        first, last = _date_range(start, days, today)
        params = {
            "latitude": ",".join(f"{loc.lat:.4f}" for loc in locs),
            "longitude": ",".join(f"{loc.lon:.4f}" for loc in locs),
            "elevation": ",".join(f"{loc.ele:.0f}" for loc in locs),
            "hourly": ",".join(DET_VARS),
            "daily": "sunrise,sunset",
            "models": DETERMINISTIC_MODEL,
            "timeformat": "unixtime",
            "timezone": "auto",
            "wind_speed_unit": "ms",
            "start_date": first,
            "end_date": last,
        }
        res = self.fetcher.get_json(FORECAST_URL, params)
        out = []
        for loc, item in zip(locs, _as_list(res.data), strict=True):
            hourly = item["hourly"]
            daily = item.get("daily", {})
            out.append(
                PointForecast(
                    loc=loc,
                    times=np.array(hourly["time"], dtype=np.int64),
                    vars={v: _arr(hourly[v]) for v in DET_VARS if v in hourly},
                    utc_offset_s=int(item.get("utc_offset_seconds", 0)),
                    timezone=item.get("timezone", "GMT"),
                    model=DETERMINISTIC_MODEL,
                    fetched_at=res.fetched_at,
                    sunrise=[int(x) for x in daily.get("sunrise", []) if x is not None],
                    sunset=[int(x) for x in daily.get("sunset", []) if x is not None],
                )
            )
        return out

    def ensemble(
        self, locs: list[Location], start: dt.date, days: int, today: dt.date
    ) -> list[PointEnsemble]:
        first, last = _date_range(start, days, today)
        params = {
            "latitude": ",".join(f"{loc.lat:.4f}" for loc in locs),
            "longitude": ",".join(f"{loc.lon:.4f}" for loc in locs),
            "elevation": ",".join(f"{loc.ele:.0f}" for loc in locs),
            "hourly": ",".join(ENS_VARS),
            "models": ENSEMBLE_MODEL,
            "timeformat": "unixtime",
            "timezone": "auto",
            "wind_speed_unit": "ms",
            "start_date": first,
            "end_date": last,
        }
        res = self.fetcher.get_json(ENSEMBLE_URL, params)
        out = []
        for loc, item in zip(locs, _as_list(res.data), strict=True):
            hourly = item["hourly"]
            variables: dict[str, np.ndarray] = {}
            for v in ENS_VARS:
                if v not in hourly:
                    continue
                members = [_arr(hourly[v])]  # the control run
                k = 1
                while f"{v}_member{k:02d}" in hourly:
                    members.append(_arr(hourly[f"{v}_member{k:02d}"]))
                    k += 1
                variables[v] = np.vstack(members)
            out.append(
                PointEnsemble(
                    loc=loc,
                    times=np.array(hourly["time"], dtype=np.int64),
                    vars=variables,
                    model=ENSEMBLE_MODEL,
                    fetched_at=res.fetched_at,
                )
            )
        return out

    def elevation(self, coords: list[tuple[float, float]]) -> list[float | None]:
        out: list[float | None] = []
        for i in range(0, len(coords), 100):
            batch = coords[i : i + 100]
            params = {
                "latitude": ",".join(f"{lat:.5f}" for lat, _ in batch),
                "longitude": ",".join(f"{lon:.5f}" for _, lon in batch),
            }
            res = self.fetcher.get_json(ELEVATION_URL, params)
            out += [None if e is None else float(e) for e in res.data["elevation"]]
        return out

    def geocode(self, name: str, count: int = 8) -> list[dict]:
        params = {"name": name, "count": count, "language": "en", "countryCode": "FI"}
        res = self.fetcher.get_json(GEOCODING_URL, params)
        return [
            {
                "name": r["name"],
                "lat": r["latitude"],
                "lon": r["longitude"],
                "ele": r.get("elevation"),
                "region": ", ".join(x for x in (r.get("admin2"), r.get("admin1")) if x),
            }
            for r in res.data.get("results", [])
        ]

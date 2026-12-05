"""Weather hazard rules.

Every rule works on numpy arrays whose LAST axis is time (hours). The same rule therefore runs
on a deterministic forecast (chunks, hours) and on an ensemble (chunks, members, hours).

Levels: 0 none, 1 advisory, 2 caution, 3 danger. `unknown` marks cells where the inputs were
missing: those are never treated as safe. `hard` marks cells where a danger is a hard stop.

All thresholds are PROVISIONAL until each source note below is checked and cited in the report.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

NONE, ADVISORY, CAUTION, DANGER = 0, 1, 2, 3
LEVEL_NAMES = {NONE: "none", ADVISORY: "advisory", CAUTION: "caution", DANGER: "danger"}

Weather = dict[str, np.ndarray]


@dataclass
class RuleOutput:
    level: np.ndarray  # int8
    unknown: np.ndarray  # bool
    hard: np.ndarray  # bool
    value: np.ndarray  # float: the number that drives the rule (for messages)


@dataclass(frozen=True)
class HazardSpec:
    code: str
    label: str
    unit: str
    worst: str  # "max" or "min": which extreme of `value` is the bad one
    source: str
    fn: Callable[[Weather, np.ndarray], RuleOutput]


def _w(w: Weather, name: str, like: np.ndarray) -> np.ndarray:
    v = w.get(name)
    return np.full(like.shape, np.nan) if v is None else v


def _empty(shape) -> tuple[np.ndarray, np.ndarray]:
    return np.zeros(shape, dtype=np.int8), np.zeros(shape, dtype=bool)


# --- thunderstorm ------------------------------------------------------------------------------
def thunderstorm(w: Weather, exposed: np.ndarray) -> RuleOutput:
    code = w["weather_code"]
    cape = _w(w, "cape", code)
    precip = _w(w, "precipitation", code)
    level, hard = _empty(code.shape)
    level[(cape >= 500) & (precip > 0)] = ADVISORY
    level[(cape >= 1000) & (precip >= 0.5)] = CAUTION
    level[np.isin(code, (95, 96, 99))] = DANGER
    hard = (level == DANGER) & exposed
    unknown = np.isnan(code) & np.isnan(cape)
    return RuleOutput(level, unknown, hard, np.nan_to_num(cape, nan=0.0))


# --- wind --------------------------------------------------------------------------------------
GUST_EXPOSED = (10.0, 15.0, 20.0)  # advisory, caution, danger (m/s)
GUST_SHELTERED = (15.0, 20.0, 25.0)


def wind(w: Weather, exposed: np.ndarray) -> RuleOutput:
    gust = w["wind_gusts_10m"]
    exp = np.broadcast_to(exposed, gust.shape)
    level, _ = _empty(gust.shape)
    for lvl, (te, ts) in enumerate(zip(GUST_EXPOSED, GUST_SHELTERED, strict=True), start=1):
        level[np.where(exp, gust >= te, gust >= ts)] = lvl
    hard = (level == DANGER) & exp
    return RuleOutput(level, np.isnan(gust), hard, gust)


# --- cold / wind chill -------------------------------------------------------------------------
def wind_chill_c(temp_c: np.ndarray, wind_ms: np.ndarray) -> np.ndarray:
    """Wind chill (JAG/TI formula, used by Environment Canada and FMI).

    Valid for T <= 10 C and wind > 4.8 km/h; outside that range the air temperature is returned.
    """
    v = wind_ms * 3.6
    with np.errstate(invalid="ignore"):
        vp = np.power(np.maximum(v, 0.0), 0.16)
        wc = 13.12 + 0.6215 * temp_c - 11.37 * vp + 0.3965 * temp_c * vp
    valid = (temp_c <= 10.0) & (v > 4.8)
    return np.where(valid, wc, temp_c)


COLD_BANDS = (-10.0, -28.0, -40.0)  # advisory, caution, danger (wind chill, C)


def cold(w: Weather, exposed: np.ndarray) -> RuleOutput:
    t = w["temperature_2m"]
    wc = wind_chill_c(t, _w(w, "wind_speed_10m", t))
    wc = np.where(np.isnan(wc), t, wc)
    level, _ = _empty(t.shape)
    for lvl, band in enumerate(COLD_BANDS, start=1):
        level[wc <= band] = lvl
    return RuleOutput(level, np.isnan(t), level == DANGER, wc)


# --- wet-cold (hypothermia) ----------------------------------------------------------------------
def wet_cold(w: Weather, exposed: np.ndarray) -> RuleOutput:
    t = w["temperature_2m"]
    p = _w(w, "precipitation", t)
    ws = _w(w, "wind_speed_10m", t)
    band = (t >= 0) & (t <= 10)
    level, hard = _empty(t.shape)
    level[band & (p >= 0.3) & (ws >= 5)] = ADVISORY
    level[band & (p >= 1.0) & (ws >= 8)] = CAUTION
    unknown = np.isnan(t) | np.isnan(p)
    return RuleOutput(level, unknown, hard, np.nan_to_num(p, nan=0.0))


# --- ice and snow underfoot --------------------------------------------------------------------------
def ice(w: Weather, exposed: np.ndarray) -> RuleOutput:
    code = w["weather_code"]
    t = _w(w, "temperature_2m", code)
    p = _w(w, "precipitation", code)
    snow = _w(w, "snow_depth", code)
    level, _ = _empty(code.shape)

    level[np.nan_to_num(snow, nan=0.0) >= 0.30] = ADVISORY
    # Refreeze: rain above freezing within the previous 12 h, now at or below -0.5 C.
    wet_warm = ((p >= 0.2) & (t > 0.5)).astype(float)
    kernel_hits = _rolling_any(wet_warm, 12)
    level[(kernel_hits > 0) & (t <= -0.5)] = CAUTION
    level[np.isin(code, (56, 57))] = np.maximum(level[np.isin(code, (56, 57))], CAUTION)
    level[np.isin(code, (66, 67))] = DANGER
    hard = (level == DANGER) & np.broadcast_to(exposed, code.shape)
    return RuleOutput(level, np.isnan(code), hard, np.nan_to_num(snow, nan=0.0))


def _rolling_any(x: np.ndarray, window: int) -> np.ndarray:
    """For each hour, sum of x over the previous `window` hours (excluding the current one)."""
    c = np.cumsum(np.nan_to_num(x), axis=-1)
    c = np.concatenate([np.zeros(c.shape[:-1] + (1,)), c], axis=-1)
    idx = np.arange(x.shape[-1])
    lo = np.maximum(idx - window, 0)
    return c[..., idx] - c[..., lo]


# --- visibility --------------------------------------------------------------------------------
def visibility(w: Weather, exposed: np.ndarray) -> RuleOutput:
    vis = w["visibility"]
    code = _w(w, "weather_code", vis)
    exp = np.broadcast_to(exposed, vis.shape)
    level, hard = _empty(vis.shape)
    level[np.isin(code, (45, 48))] = ADVISORY
    level[exp & (vis < 1000)] = CAUTION
    level[~exp & (vis < 200)] = CAUTION
    level[exp & (vis < 200)] = DANGER
    return RuleOutput(level, np.isnan(vis), hard, vis)


# --- heat ----------------------------------------------------------------------------------------
def heat(w: Weather, exposed: np.ndarray) -> RuleOutput:
    t = w["temperature_2m"]
    feels = w.get("apparent_temperature", t)
    level, hard = _empty(t.shape)
    level[feels >= 27] = ADVISORY
    level[feels >= 32] = CAUTION
    return RuleOutput(level, np.isnan(t), hard, feels)


HAZARDS: list[HazardSpec] = [
    HazardSpec(
        "thunderstorm",
        "Thunderstorm",
        "J/kg",
        "max",
        "Weather codes 95/96/99 (WMO); CAPE bands are a common convective-risk heuristic (provisional).",
        thunderstorm,
    ),
    HazardSpec(
        "wind",
        "Wind gusts",
        "m/s",
        "max",
        "Provisional gust limits; to align with FMI fell wind warning levels.",
        wind,
    ),
    HazardSpec(
        "cold",
        "Cold and wind chill",
        "C",
        "min",
        "Wind chill index (JAG/TI); bands from Environment Canada's frostbite guidance.",
        cold,
    ),
    HazardSpec(
        "wet_cold",
        "Wet and cold (hypothermia risk)",
        "mm/h",
        "max",
        "Rain + wind at 0-10 C is a classic hypothermia pattern; thresholds provisional.",
        wet_cold,
    ),
    HazardSpec(
        "ice",
        "Ice and snow underfoot",
        "m",
        "max",
        "Freezing rain/drizzle codes 56/57/66/67 (WMO); refreeze heuristic provisional.",
        ice,
    ),
    HazardSpec(
        "visibility",
        "Low visibility",
        "m",
        "min",
        "Provisional limits for navigation on open fells.",
        visibility,
    ),
    HazardSpec(
        "heat",
        "Heat",
        "C",
        "max",
        "Feels-like temperature bands, provisional.",
        heat,
    ),
]

HAZARD_BY_CODE = {h.code: h for h in HAZARDS}

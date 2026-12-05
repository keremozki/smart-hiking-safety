"""Darkness: compares the arrival range with civil twilight, including polar night.

Civil dusk (sun 6 deg below the horizon) is used as "dark" rather than sunset: in Finland the
twilight lasts long and is still usable light. Calculated locally with `astral`.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from functools import lru_cache
from zoneinfo import ZoneInfo

from astral import Observer
from astral.sun import dawn, dusk, elevation, sunrise, sunset

from hikesafe.engine.hazards.rules import ADVISORY, CAUTION, DANGER, NONE

FINLAND_TZ = ZoneInfo("Europe/Helsinki")
DUSK_MARGIN_S = 30 * 60  # PROVISIONAL: finishing within 30 min of civil dusk = caution


@dataclass
class DaylightInfo:
    date: dt.date
    kind: str  # "normal" | "polar_night" | "midnight_sun"
    civil_dawn: dt.datetime | None
    sunrise: dt.datetime | None
    sunset: dt.datetime | None
    civil_dusk: dt.datetime | None


@dataclass
class DarknessResult:
    level: int
    hard: bool
    message: str
    daylight: DaylightInfo
    margin_s: float | None  # civil dusk minus latest arrival (negative = after dark)


@lru_cache(maxsize=512)
def daylight_for(lat: float, lon: float, date: dt.date) -> DaylightInfo:
    obs = Observer(latitude=lat, longitude=lon)

    def safe(fn):
        try:
            return fn(obs, date=date, tzinfo=FINLAND_TZ)
        except ValueError:
            return None

    c_dawn, c_dusk = safe(dawn), safe(dusk)
    rise, set_ = safe(sunrise), safe(sunset)
    # Near midsummer, evening dusk falls after midnight; astral then returns the previous
    # night's dusk (before dawn). Take the dusk that follows this day's dawn instead.
    if c_dawn is not None and c_dusk is not None and c_dusk <= c_dawn:
        try:
            c_dusk = dusk(obs, date=date + dt.timedelta(days=1), tzinfo=FINLAND_TZ)
        except ValueError:
            c_dusk = None
    if rise is not None and set_ is not None and set_ <= rise:
        try:
            set_ = sunset(obs, date=date + dt.timedelta(days=1), tzinfo=FINLAND_TZ)
        except ValueError:
            set_ = None
    if c_dawn is None or c_dusk is None:
        noon = dt.datetime.combine(date, dt.time(12, 0), FINLAND_TZ)
        kind = "polar_night" if elevation(obs, noon) < -6 else "midnight_sun"
        return DaylightInfo(date, kind, None, rise, set_, None)
    return DaylightInfo(date, "normal", c_dawn, rise, set_, c_dusk)


def assess_darkness(
    lat: float,
    lon: float,
    start: dt.datetime,
    end_early: dt.datetime,
    end_late: dt.datetime,
    night_hike: bool = False,
) -> DarknessResult:
    info = daylight_for(lat, lon, start.astimezone(FINLAND_TZ).date())
    if night_hike:
        return DarknessResult(
            NONE, False, "Night hike planned: darkness check turned off.", info, None
        )
    if info.kind == "midnight_sun":
        return DarknessResult(NONE, False, "Midnight sun: daylight all day.", info, None)
    if info.kind == "polar_night":
        return DarknessResult(
            DANGER,
            True,
            "Polar night: the sun stays far below the horizon all day, so there is no usable "
            "daylight. Only plan this as a night hike with lights.",
            info,
            None,
        )

    assert info.civil_dawn and info.civil_dusk
    margin = (info.civil_dusk - end_late).total_seconds()
    hhmm = info.civil_dusk.strftime("%H:%M")
    dawn_hhmm = info.civil_dawn.strftime("%H:%M")
    light_s = (info.civil_dusk - info.civil_dawn).total_seconds()
    hike_s = (end_late - start).total_seconds()

    # Collect every darkness issue, then report the worst (an early start must never hide
    # a finish long after dark).
    issues: list[tuple[int, bool, str]] = []
    if hike_s > light_s:
        issues.append(
            (
                DANGER,
                True,
                f"The hike (up to {hike_s / 3600:.0f} h) is longer than the usable daylight "
                f"({_hm(light_s)}, civil dawn {dawn_hhmm} to dusk {hhmm}). Shorten it, split it over "
                "two days, or plan the dark section as a night hike.",
            )
        )
    if end_early > info.civil_dusk:
        issues.append(
            (DANGER, True, f"You will still be on the trail after dark (civil dusk {hhmm}).")
        )
    elif margin < 0:
        issues.append(
            (
                DANGER,
                True,
                f"If the hike runs at the slower end of the estimate you finish after dark "
                f"(civil dusk {hhmm}, {abs(margin) / 60:.0f} min short).",
            )
        )
    elif margin < DUSK_MARGIN_S:
        issues.append(
            (
                CAUTION,
                False,
                f"Tight daylight: you finish only {margin / 60:.0f} min before dark (civil dusk {hhmm}).",
            )
        )
    elif info.sunset and end_late > info.sunset:
        issues.append(
            (
                ADVISORY,
                False,
                f"You finish after sunset but before dark (civil dusk {hhmm}). Bring a headlamp.",
            )
        )
    if start < info.civil_dawn:
        issues.append((CAUTION, False, f"You start before first light (civil dawn {dawn_hhmm})."))

    if not issues:
        return DarknessResult(
            NONE, False, f"Daylight is sufficient (civil dusk {hhmm}).", info, margin
        )
    issues.sort(key=lambda x: -x[0])
    level, hard, _ = issues[0]
    message = " ".join(msg for _, _, msg in issues[:2])
    return DarknessResult(level, hard, message, info, margin)


def _hm(seconds: float) -> str:
    h, m = divmod(int(seconds) // 60, 60)
    return f"{h} h {m:02d} min"

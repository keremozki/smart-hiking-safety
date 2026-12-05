import datetime as dt

import numpy as np
import pytest

from hikesafe.engine.hazards.darkness import FINLAND_TZ, assess_darkness, daylight_for
from hikesafe.engine.hazards.rules import (
    ADVISORY,
    CAUTION,
    DANGER,
    NONE,
    cold,
    heat,
    ice,
    thunderstorm,
    visibility,
    wet_cold,
    wind,
    wind_chill_c,
)

EXP = np.array([True])
SHEL = np.array([False])


def wx(**kw) -> dict[str, np.ndarray]:
    return {k: np.atleast_1d(np.asarray(v, dtype=float)) for k, v in kw.items()}


# --- wind ---------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "gust,exposed,level",
    [
        (9.9, EXP, NONE),
        (10, EXP, ADVISORY),
        (15, EXP, CAUTION),
        (20, EXP, DANGER),
        (14.9, SHEL, NONE),
        (20, SHEL, CAUTION),
        (25, SHEL, DANGER),
    ],
)
def test_wind_thresholds(gust, exposed, level):
    assert wind(wx(wind_gusts_10m=gust), exposed).level[0] == level


def test_wind_hard_stop_only_when_exposed():
    assert wind(wx(wind_gusts_10m=26), EXP).hard[0]
    assert not wind(wx(wind_gusts_10m=26), SHEL).hard[0]


# --- cold -----------------------------------------------------------------------------------------
def test_wind_chill_known_value():
    # Environment Canada table: -20 C air, 30 km/h wind -> about -33
    assert wind_chill_c(np.array([-20.0]), np.array([30 / 3.6]))[0] == pytest.approx(-32.6, abs=0.2)


def test_wind_chill_outside_validity_is_air_temperature():
    assert wind_chill_c(np.array([15.0]), np.array([10.0]))[0] == 15.0
    assert wind_chill_c(np.array([-5.0]), np.array([1.0]))[0] == -5.0


@pytest.mark.parametrize("t,level", [(-5, NONE), (-12, ADVISORY), (-30, CAUTION), (-41, DANGER)])
def test_cold_bands_calm(t, level):
    assert cold(wx(temperature_2m=t, wind_speed_10m=0.5), EXP).level[0] == level


# --- other rules ----------------------------------------------------------------------------------
def test_thunderstorm():
    assert thunderstorm(wx(weather_code=95, cape=0, precipitation=0), EXP).level[0] == DANGER
    assert thunderstorm(wx(weather_code=95, cape=0, precipitation=0), EXP).hard[0]
    assert not thunderstorm(wx(weather_code=95, cape=0, precipitation=0), SHEL).hard[0]
    assert thunderstorm(wx(weather_code=80, cape=1200, precipitation=1), EXP).level[0] == CAUTION
    assert thunderstorm(wx(weather_code=3, cape=50, precipitation=0), EXP).level[0] == NONE


def test_wet_cold():
    assert (
        wet_cold(wx(temperature_2m=4, precipitation=1.5, wind_speed_10m=9), EXP).level[0] == CAUTION
    )
    assert wet_cold(wx(temperature_2m=15, precipitation=3, wind_speed_10m=12), EXP).level[0] == NONE


def test_ice_freezing_rain_and_refreeze():
    assert ice(wx(weather_code=66, temperature_2m=-1, precipitation=1), EXP).level[0] == DANGER
    # 3 hours of rain above freezing, then -2 C -> refreeze caution in the last hour
    series = wx(
        weather_code=[61, 61, 61, 3], temperature_2m=[2, 2, 1, -2], precipitation=[1, 1, 1, 0]
    )
    out = ice({k: v[None, :] for k, v in series.items()}, EXP[:, None])
    assert out.level[0, -1] == CAUTION and out.level[0, 0] == NONE


def test_visibility():
    assert visibility(wx(visibility=800, weather_code=45), EXP).level[0] == CAUTION
    assert visibility(wx(visibility=800, weather_code=45), SHEL).level[0] == ADVISORY
    assert visibility(wx(visibility=150, weather_code=45), EXP).level[0] == DANGER


def test_heat():
    assert heat(wx(temperature_2m=30, apparent_temperature=33), EXP).level[0] == CAUTION


# --- safety properties ------------------------------------------------------------------------------
def test_more_wind_never_lowers_wind_level():
    g = np.linspace(0, 40, 400)
    lv = wind(wx(wind_gusts_10m=g), EXP).level
    assert np.all(np.diff(lv) >= 0)


def test_colder_never_lowers_cold_level():
    t = np.linspace(10, -50, 600)
    lv = cold(wx(temperature_2m=t, wind_speed_10m=np.full_like(t, 6.0)), EXP).level
    assert np.all(np.diff(lv) >= 0)


def test_missing_data_is_unknown_not_safe():
    out = wind(wx(wind_gusts_10m=np.nan), EXP)
    assert out.unknown[0] and out.level[0] == NONE  # level alone would look safe: unknown flags it
    assert cold(wx(temperature_2m=np.nan, wind_speed_10m=3), EXP).unknown[0]


def test_rules_work_on_ensemble_shapes():
    gusts = np.full((3, 51, 24), 12.0)  # (chunks, members, hours)
    out = wind({"wind_gusts_10m": gusts}, np.array([True, False, True])[:, None, None])
    assert out.level.shape == gusts.shape
    assert out.level[0, 0, 0] == ADVISORY and out.level[1, 0, 0] == NONE


# --- darkness ---------------------------------------------------------------------------------------
def at(day: dt.date, h: int, m: int = 0) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(h, m), FINLAND_TZ)


def test_utsjoki_december_has_twilight_but_no_sunrise():
    info = daylight_for(69.9, 27.0, dt.date(2026, 12, 21))
    assert info.kind == "normal" and info.sunrise is None and info.civil_dusk is not None


def test_polar_night_and_midnight_sun():
    assert daylight_for(78.2, 15.6, dt.date(2026, 12, 21)).kind == "polar_night"  # Svalbard
    assert daylight_for(69.9, 27.0, dt.date(2026, 6, 21)).kind == "midnight_sun"


def test_short_hike_in_daylight_is_fine():
    d = dt.date(2026, 6, 1)
    r = assess_darkness(61.0, 25.0, at(d, 10), at(d, 13), at(d, 14))
    assert r.level == NONE


def test_long_december_hike_is_hard_stop_even_with_early_start():
    d = dt.date(2026, 12, 6)
    r = assess_darkness(68.2, 23.9, at(d, 8), at(d, 21), at(d, 23))
    assert r.level == DANGER and r.hard
    assert "longer than the usable daylight" in r.message


def test_tight_finish_is_caution():
    d = dt.date(2026, 3, 1)
    info = daylight_for(61.0, 25.0, d)
    end = info.civil_dusk - dt.timedelta(minutes=15)
    r = assess_darkness(61.0, 25.0, at(d, 12), end - dt.timedelta(minutes=30), end)
    assert r.level == CAUTION and not r.hard


def test_night_hike_turns_check_off():
    d = dt.date(2026, 12, 6)
    assert (
        assess_darkness(68.2, 23.9, at(d, 8), at(d, 21), at(d, 23), night_hike=True).level == NONE
    )

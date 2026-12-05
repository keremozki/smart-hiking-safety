import datetime as dt

import httpx
import pytest
import respx

from hikesafe.engine.weather.fetcher import Fetcher, FetchError, request_key
from hikesafe.engine.weather.openmeteo import ENSEMBLE_URL, FORECAST_URL, Location, OpenMeteo

TODAY = dt.date(2026, 12, 5)


def forecast_payload(n_hours=3):
    return {
        "utc_offset_seconds": 7200,
        "timezone": "Europe/Helsinki",
        "hourly": {
            "time": [1796421600 + 3600 * i for i in range(n_hours)],
            "temperature_2m": [-3.0, None, -2.0][:n_hours],
            "wind_gusts_10m": [9.5, 9.4, 9.7][:n_hours],
        },
        "daily": {"sunrise": [1796462986], "sunset": [1796468312]},
    }


@respx.mock
def test_forecast_parsing_and_nulls(tmp_path):
    respx.get(FORECAST_URL).mock(return_value=httpx.Response(200, json=forecast_payload()))
    om = OpenMeteo(Fetcher("live", cache_path=tmp_path / "c.sqlite"))
    [pf] = om.forecast([Location(68.0, 24.0, 800)], TODAY, 1, TODAY)
    assert pf.timezone == "Europe/Helsinki"
    t = pf.get("temperature_2m")
    assert t[0] == -3.0 and t[1] != t[1]  # None -> NaN
    assert pf.get("visibility").shape == (3,)  # absent variable -> all NaN, never zeros


@respx.mock
def test_ensemble_members_stacked(tmp_path):
    hourly = {"time": [1, 2], "wind_gusts_10m": [5.0, 6.0]}
    for k in range(1, 51):
        hourly[f"wind_gusts_10m_member{k:02d}"] = [5.0 + k, 6.0]
    respx.get(ENSEMBLE_URL).mock(return_value=httpx.Response(200, json={"hourly": hourly}))
    om = OpenMeteo(Fetcher("live"))
    [pe] = om.ensemble([Location(68.0, 24.0, 800)], TODAY, 1, TODAY)
    assert pe.n_members == 51 and pe.get("wind_gusts_10m")[50, 0] == 55.0


@respx.mock
def test_cache_avoids_second_call(tmp_path):
    route = respx.get(FORECAST_URL).mock(return_value=httpx.Response(200, json=forecast_payload()))
    f = Fetcher("live", cache_path=tmp_path / "c.sqlite")
    f.get_json(FORECAST_URL, {"a": 1})
    second = f.get_json(FORECAST_URL, {"a": 1})
    assert route.call_count == 1 and second.from_cache


@respx.mock
def test_record_then_replay_offline(tmp_path):
    respx.get(FORECAST_URL).mock(return_value=httpx.Response(200, json=forecast_payload()))
    snap = tmp_path / "snap"
    Fetcher("record", snapshot_dir=snap).get_json(FORECAST_URL, {"a": 1})
    respx.reset()
    replay = Fetcher("replay", snapshot_dir=snap)
    assert replay.get_json(FORECAST_URL, {"a": 1}).data["timezone"] == "Europe/Helsinki"
    with pytest.raises(FetchError, match="no saved response"):
        replay.get_json(FORECAST_URL, {"a": 2})


@respx.mock
def test_api_error_is_reported():
    respx.get(FORECAST_URL).mock(
        return_value=httpx.Response(400, json={"error": True, "reason": "bad variable"})
    )
    with pytest.raises(FetchError, match="400"):
        Fetcher("live").get_json(FORECAST_URL, {})


def test_request_key_ignores_param_order():
    assert request_key("u", {"a": 1, "b": 2}) == request_key("u", {"b": 2, "a": 1})


def test_date_range_beyond_forecast_rejected():
    om = OpenMeteo(Fetcher("live"))
    with pytest.raises(ValueError, match="beyond the forecast range"):
        om.forecast([Location(68, 24, 300)], TODAY + dt.timedelta(days=30), 1, TODAY)


# --- official FMI warnings ------------------------------------------------------------------------
from pathlib import Path  # noqa: E402

from hikesafe.engine.weather.fmi_warnings import parse_feed, point_in_polygon, relevant  # noqa: E402

FEED = (Path(__file__).parent / "fixtures" / "fmi_warnings_feed.xml").read_text(encoding="utf-8")


def test_parse_warning_feed():
    ws = parse_feed(FEED)
    assert len(ws) == 10
    assert all(w.polygons and w.onset < w.expires for w in ws)


def test_point_in_polygon():
    square = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)]
    assert point_in_polygon(0.5, 0.5, square)
    assert not point_in_polygon(1.5, 0.5, square)


def test_relevant_warnings_by_place_and_time():
    ws = parse_feed(FEED)
    lapland = next(w for w in ws if w.areas == ["Lapland"])
    poly = lapland.polygons[0]
    inside = (sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly))
    if not point_in_polygon(*inside, poly):  # centroid of a concave area can fall outside
        inside = poly[0]
    during = lapland.onset + (lapland.expires - lapland.onset) / 2
    hit = relevant(ws, [inside], during, during + dt.timedelta(hours=1))
    assert lapland in hit
    after = relevant(
        ws,
        [inside],
        lapland.expires + dt.timedelta(hours=1),
        lapland.expires + dt.timedelta(hours=2),
    )
    assert lapland not in after
    helsinki_sea = relevant(ws, [(60.17, 24.94)], lapland.onset, lapland.expires)
    assert lapland not in helsinki_sea

import math

import pytest

from hikesafe.engine.pace.timetable import build_timetable, snow_factor, tobler_kmh
from hikesafe.engine.route.gpx import GpxError, parse_gpx
from hikesafe.engine.route.model import (
    RoutePoint,
    coarse_groups,
    make_chunks,
    mark_exposure,
    resample,
    with_distances,
)


def line(n_km: float, ele_gain: float = 0.0, lat0: float = 68.0) -> list[RoutePoint]:
    """A straight north-going line of n_km with a linear climb."""
    dlat = n_km / 111.195
    return [RoutePoint(lat0, 24.0, 300.0), RoutePoint(lat0 + dlat, 24.0, 300.0 + ele_gain)]


def test_tobler_flat_and_slopes():
    assert tobler_kmh(0.0) == pytest.approx(6 * math.exp(-0.175))  # ~5.04 km/h on the flat
    assert tobler_kmh(-0.05) == pytest.approx(6.0)  # fastest on a gentle descent
    assert tobler_kmh(0.2) < tobler_kmh(0.1) < tobler_kmh(0.0)


def test_resample_spacing_and_end_kept():
    pts = resample(line(1.05), step_m=100)
    assert len(pts) == 12  # 0..1000 every 100 m, plus the end at ~1050
    assert pts[1].dist_m == pytest.approx(100)
    assert pts[-1].dist_m == pytest.approx(1050, abs=2)


def test_resample_carries_names():
    raw = line(1.0)
    raw[-1].name = "Summit"
    pts = resample(raw)
    assert pts[-1].name == "Summit"


def test_resample_rejects_degenerate():
    with pytest.raises(ValueError):
        resample([RoutePoint(68, 24)])
    with pytest.raises(ValueError):
        resample([RoutePoint(68, 24), RoutePoint(68, 24)])


def test_flat_kilometre_time_and_ranges():
    pts = resample(line(1.0))
    tt = build_timetable(pts, "average", break_min_per_hour=0)
    expected = 1000 / (tobler_kmh(0.0) / 3.6)
    assert tt.total_mid_s == pytest.approx(expected, rel=0.01)
    assert tt.early_s[-1] < tt.mid_s[-1] < tt.late_s[-1]
    # the range widens along the route
    gaps = [late - early for early, late in zip(tt.early_s, tt.late_s, strict=True)]
    assert gaps == sorted(gaps)


def test_pace_and_breaks():
    pts = resample(line(5.0, ele_gain=400))
    slow = build_timetable(pts, "slower", 0).total_mid_s
    avg = build_timetable(pts, "average", 0).total_mid_s
    fast = build_timetable(pts, "faster", 0).total_mid_s
    assert slow > avg > fast
    with_breaks = build_timetable(pts, "average", 10).total_mid_s
    assert with_breaks == pytest.approx(avg * (1 + 10 / 60), rel=1e-6)
    with pytest.raises(ValueError):
        build_timetable(pts, "sprint")


def test_snow_slows_pace():
    assert snow_factor(None) == 1.0
    assert snow_factor(0.05) == 1.0
    assert snow_factor(0.15) == 0.8
    assert snow_factor(0.5) == 0.6
    pts = resample(line(2.0))
    assert build_timetable(pts, snow_depth_m=0.5).total_mid_s > build_timetable(pts).total_mid_s


def test_exposure_by_treeline():
    pts = with_distances([RoutePoint(68.0, 24.0, 300), RoutePoint(68.01, 24.0, 700)])
    mark_exposure(pts)
    assert [p.exposed for p in pts] == [False, True]
    south = with_distances([RoutePoint(61.0, 25.0, 700)])
    mark_exposure(south)
    assert not south[0].exposed


def test_chunks_cover_route_and_pick_highest():
    pts = resample(line(10.0, ele_gain=500))
    mark_exposure(pts)
    chunks = make_chunks(pts)
    assert chunks[0].start_idx == 0 and chunks[-1].end_idx == len(pts) - 1
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.start_idx == a.end_idx + 1
    for c in chunks:
        seg = pts[c.start_idx : c.end_idx + 1]
        assert pts[c.sample_idx].ele == max(p.ele for p in seg)


def test_chunk_count_is_capped():
    pts = resample(line(120.0, ele_gain=0))
    assert len(make_chunks(pts, max_count=20)) <= 20


def test_coarse_groups():
    assert coarse_groups([None] * 5, max_count=12) == [0, 1, 2, 3, 4]
    g = coarse_groups([None] * 30, max_count=12)
    assert max(g) == 11 and g == sorted(g)


GPX = """<?xml version="1.0"?>
<gpx version="1.1" creator="test" xmlns="http://www.topografix.com/GPX/1/1">
  <trk><name>Test loop</name><trkseg>
    <trkpt lat="68.0" lon="24.0"><ele>300</ele></trkpt>
    <trkpt lat="68.01" lon="24.0"><ele>350</ele></trkpt>
  </trkseg></trk>
</gpx>"""


def test_parse_gpx_track():
    name, pts = parse_gpx(GPX)
    assert name == "Test loop" and len(pts) == 2 and pts[1].ele == 350


def test_parse_gpx_errors():
    with pytest.raises(GpxError):
        parse_gpx("not xml")
    with pytest.raises(GpxError):
        parse_gpx('<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1"></gpx>')

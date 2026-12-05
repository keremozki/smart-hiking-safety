import datetime as dt

import numpy as np

from hikesafe.engine.assess.assessment import (
    ChunkInfo,
    Finding,
    decide,
    evaluate,
    likelihood_of,
    prepare,
)
from hikesafe.engine.hazards.darkness import FINLAND_TZ, assess_darkness
from hikesafe.engine.optimizer.best_time import find_best_times

DAY = dt.date(2026, 6, 10)  # long daylight, so darkness stays out of the way
T0 = dt.datetime.combine(DAY, dt.time(0, 0), FINLAND_TZ).timestamp()
H = 48
TIMES = (T0 + 3600 * np.arange(H)).astype(np.int64)


def calm(c: int = 2) -> dict[str, np.ndarray]:
    shape = (c, H)
    return {
        "temperature_2m": np.full(shape, 12.0),
        "apparent_temperature": np.full(shape, 11.0),
        "wind_speed_10m": np.full(shape, 3.0),
        "wind_gusts_10m": np.full(shape, 6.0),
        "precipitation": np.zeros(shape),
        "snowfall": np.zeros(shape),
        "snow_depth": np.zeros(shape),
        "visibility": np.full(shape, 30000.0),
        "cape": np.zeros(shape),
        "weather_code": np.full(shape, 1.0),
    }


CHUNKS = [ChunkInfo(0.0, 2.0, None, False), ChunkInfo(2.0, 4.0, "Summit", True)]
EXPOSED = np.array([False, True])
EARLY = np.array([0.0, 3000.0])
LATE = np.array([3600.0, 9000.0])


def darkness(t: float):
    s = dt.datetime.fromtimestamp(t, FINLAND_TZ)
    return assess_darkness(61.0, 25.0, s, s + dt.timedelta(hours=2), s + dt.timedelta(hours=3))


def run(det, ens=None, start_h=10):
    pf = prepare(TIMES, det, ens, EXPOSED, CHUNKS, EARLY, LATE)
    t = T0 + start_h * 3600
    return evaluate(pf, t, darkness(t))


def test_calm_day_is_good():
    a = run(calm())
    assert a.verdict == "good" and a.findings == []


def test_storm_gust_on_exposed_summit_is_dont_go():
    det = calm()
    det["wind_gusts_10m"][1, 11:13] = 24.0  # summit, while we are there
    a = run(det)
    assert a.verdict == "dont_go"
    assert a.reasons[0].code == "wind" and a.reasons[0].hard_stop
    assert "Summit" in a.reasons[0].message


def test_same_gust_after_we_left_does_not_count():
    det = calm()
    det["wind_gusts_10m"][1, 20:22] = 24.0  # long after the late estimate
    assert run(det).verdict == "good"


def test_ensemble_probability_sets_likelihood():
    det = calm()
    ens = {k: np.repeat(v[:, None, :], 51, axis=1) for k, v in calm().items()}
    ens["wind_gusts_10m"][1, :15, 11] = 24.0  # 15 of 51 versions (29%) show danger on the summit
    a = run(det, ens)
    wind_f = next(f for f in a.findings if f.code == "wind")
    assert wind_f.likelihood == "possible" and abs(wind_f.probability - 15 / 51) < 1e-9
    assert a.verdict == "reconsider"  # a hard stop that is possible


def test_missing_data_blocks_good():
    det = calm()
    det["visibility"][:] = np.nan
    a = run(det)
    assert a.verdict == "care" and any("visibility" in u for u in a.unknowns)


def test_likelihood_words():
    assert likelihood_of(0.6, False) == "likely"
    assert likelihood_of(0.3, False) == "possible"
    assert likelihood_of(0.1, False) == "unlikely"
    assert likelihood_of(0.01, False) is None
    assert likelihood_of(0.01, True) == "possible"  # main forecast hit: at least possible
    assert likelihood_of(None, True) == "likely"  # no ensemble: conservative


def f(level, likelihood="likely", hard=False):
    return Finding("x", "X", level, likelihood, None, hard, likelihood if hard else None, "", "")


def test_verdict_table():
    assert decide([], []) == "good"
    assert decide([f(1)], []) == "good"
    assert decide([f(2, "unlikely")], []) == "good"
    assert decide([f(2, "possible")], []) == "care"
    assert decide([f(3, "unlikely")], []) == "care"
    assert decide([f(3, "likely")], []) == "reconsider"
    assert decide([f(3, "possible", hard=True)], []) == "reconsider"
    assert decide([f(3, "likely", hard=True)], []) == "dont_go"
    assert decide([], ["missing visibility"]) == "care"


def test_best_time_avoids_the_storm():
    det = calm()
    det["wind_gusts_10m"][1, 6:16] = 24.0  # summit stormy 06:00-15:59
    pf = prepare(TIMES, det, None, EXPOSED, CHUNKS, EARLY, LATE)
    best = find_best_times(pf, darkness, T0 + 6 * 3600, T0 + 20 * 3600, exclude_ts=None)
    assert best.candidates, best.message
    first = dt.datetime.fromtimestamp(best.candidates[0].start_ts, FINLAND_TZ)
    assert first.hour >= 15  # first clean slot after the storm
    assert all(c.assessment.verdict != "dont_go" for c in best.candidates)


def test_best_time_reports_when_nothing_fits():
    det = calm()
    det["wind_gusts_10m"][1, :] = 24.0
    pf = prepare(TIMES, det, None, EXPOSED, CHUNKS, EARLY, LATE)
    best = find_best_times(pf, darkness, T0, T0 + 30 * 3600)
    assert best.candidates == [] and "wind gusts" in best.message

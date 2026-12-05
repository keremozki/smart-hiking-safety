"""End-to-end analysis: route + start time -> timetable, corrected weather, verdict, best times.

The pipeline is the only place that talks to the outside world (through `OpenMeteo`). Every
step below it is a pure function, tested on its own with saved data.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np

from hikesafe.engine import config
from hikesafe.engine.assess.assessment import (
    Assessment,
    ChunkInfo,
    Finding,
    PreparedForecast,
    evaluate,
    hhmm,
    prepare,
    windows,
)
from hikesafe.engine.checklist.rules import build_checklist
from hikesafe.engine.correction.base import Corrector, IdentityCorrector, SiteContext
from hikesafe.engine.hazards.darkness import FINLAND_TZ, assess_darkness
from hikesafe.engine.hazards.rules import LEVEL_NAMES, NONE
from hikesafe.engine.optimizer.best_time import find_best_times, local_label, tradeoff_text
from hikesafe.engine.pace.timetable import build_timetable
from hikesafe.engine.route.model import (
    Route,
    RoutePoint,
    coarse_groups,
    make_chunks,
    mark_exposure,
    resample,
)
from hikesafe.engine.weather.fetcher import FetchError, ReplayMissError
from hikesafe.engine.weather.fmi_warnings import fetch_warnings, relevant
from hikesafe.engine.weather.openmeteo import Location, OpenMeteo, PointEnsemble, PointForecast


class AnalysisError(ValueError):
    """A problem the user can fix (bad route, start outside the forecast range...)."""


@dataclass
class AnalysisRequest:
    name: str
    points: list[RoutePoint]
    start: dt.datetime  # timezone-aware
    source: str = "custom"
    pace: str = "average"
    break_min_per_hour: float = config.DEFAULT_BREAK_MIN_PER_HOUR
    night_hike: bool = False
    search_days: int = config.OPTIMIZER_DEFAULT_DAYS
    group_note: str | None = None
    use_correction: bool = True


def analyse(
    req: AnalysisRequest,
    om: OpenMeteo,
    corrector: Corrector | None = None,
    now: dt.datetime | None = None,
) -> dict:
    now = now or dt.datetime.now(dt.UTC)
    if req.start.tzinfo is None:
        raise AnalysisError("Start time must include a time zone.")
    if not req.use_correction or corrector is None:
        corrector = IdentityCorrector()

    # 1. Route: resample, terrain elevation, exposure, weather sample chunks.
    try:
        pts = resample(req.points)
    except ValueError as exc:
        raise AnalysisError(str(exc)) from exc
    elev_source = "Copernicus GLO-90 via Open-Meteo"
    try:
        dem = om.elevation([(p.lat, p.lon) for p in pts])
        for p, e in zip(pts, dem, strict=True):
            p.ele = e if e is not None else p.ele
    except FetchError:
        elev_source = "elevations from the uploaded file (terrain service unavailable)"
    if any(p.ele is None for p in pts):
        raise AnalysisError("Could not get elevations for the route.")
    mark_exposure(pts)
    route = Route(req.name, pts, req.source)
    chunks = make_chunks(pts)
    groups = coarse_groups(chunks)

    locs = [
        Location(pts[c.sample_idx].lat, pts[c.sample_idx].lon, pts[c.sample_idx].ele)
        for c in chunks
    ]
    n_groups = max(groups) + 1
    coarse_locs = []
    for g in range(n_groups):
        members = [i for i, gi in enumerate(groups) if gi == g]
        best = max(members, key=lambda i: locs[i].ele)
        coarse_locs.append(locs[best])

    # 2. Weather.
    start_local = req.start.astimezone(FINLAND_TZ)
    today = now.astimezone(FINLAND_TZ).date()
    try:
        det = om.forecast(locs, start_local.date(), req.search_days, today)
    except (ValueError, ReplayMissError) as exc:
        raise AnalysisError(str(exc)) from exc
    except FetchError as exc:
        raise AnalysisError(f"The weather service could not be reached: {exc}") from exc
    unknown_notes: list[str] = []
    try:
        ens = om.ensemble(coarse_locs, start_local.date(), req.search_days, today)
    except (FetchError, ValueError) as exc:
        ens = None
        unknown_notes.append(
            f"Forecast probabilities unavailable ({exc}); using the main forecast only."
        )

    times = det[0].times
    det_w = _stack_det(det)
    ens_w = _stack_ens(ens, groups, times) if ens else None

    # 3. Timetable (snow depth at the start slows the pace).
    start_ts = req.start.timestamp()
    snow = _value_at(det[0], "snow_depth", start_ts)
    tt = build_timetable(pts, req.pace, req.break_min_per_hour, snow)
    early_rel = np.array([tt.early_s[c.start_idx] for c in chunks])
    late_rel = np.array([tt.late_s[c.end_idx] for c in chunks])

    # 4. Correction (identity until the ML model is trained).
    sites = [
        SiteContext(loc.lat, loc.lon, loc.ele, c.exposed)
        for loc, c in zip(locs, chunks, strict=True)
    ]
    if corrector.info.active:
        _add_terrain(sites, om, unknown_notes)
    if ens_w is not None:
        # The ensemble lacks humidity, cloud and snow depth: borrow them from the main forecast
        # (same site and hour) so the correction model and the snow rules get complete inputs.
        n_members = next(iter(ens_w.values())).shape[1]
        for k in ("relative_humidity_2m", "cloud_cover", "snow_depth"):
            if k not in ens_w and k in det_w:
                ens_w[k] = np.repeat(det_w[k][:, None, :], n_members, axis=1)
    lead = (times - now.timestamp()) / 3600.0
    raw_det_w = det_w
    det_w = corrector.correct(det_w, times, sites, lead)
    if ens_w is not None:
        ens_w = corrector.correct(ens_w, times, sites, lead)

    # 5. Rules, evaluation at the chosen start.
    infos = [
        ChunkInfo(
            pts[c.start_idx].dist_m / 1000,
            pts[c.end_idx].dist_m / 1000,
            next((p.name for p in pts[c.start_idx : c.end_idx + 1] if p.name), None),
            c.exposed,
        )
        for c in chunks
    ]
    exposed = np.array([c.exposed for c in chunks])
    pf = prepare(times, det_w, ens_w, exposed, infos, early_rel, late_rel)
    mid_lat = float(np.mean([p.lat for p in pts]))
    mid_lon = float(np.mean([p.lon for p in pts]))

    def darkness_for(t: float):
        s = dt.datetime.fromtimestamp(t, FINLAND_TZ)
        return assess_darkness(
            mid_lat,
            mid_lon,
            s,
            s + dt.timedelta(seconds=tt.early_s[-1]),
            s + dt.timedelta(seconds=tt.late_s[-1]),
            req.night_hike,
        )

    if start_ts > times[-1] or start_ts + tt.total_late_s < times[0]:
        raise AnalysisError(
            "The start time is outside the forecast range (today to 15 days ahead)."
        )
    assessment = evaluate(pf, start_ts, darkness_for(start_ts))
    assessment.unknowns[:0] = unknown_notes

    # Official FMI warnings for the route area and hike window (shown separately, never scored).
    official: list[dict] = []
    try:
        hike_end = dt.datetime.fromtimestamp(start_ts + tt.total_late_s, dt.UTC)
        pts_for_area = [(loc.lat, loc.lon) for loc in locs]
        for w in relevant(fetch_warnings(om.fetcher), pts_for_area, req.start, hike_end):
            official.append(
                {
                    "headline": w.headline,
                    "event": w.event,
                    "severity": w.severity,
                    "onset": w.onset.astimezone(FINLAND_TZ).isoformat(timespec="minutes"),
                    "expires": w.expires.astimezone(FINLAND_TZ).isoformat(timespec="minutes"),
                    "description": w.description,
                }
            )
        warnings_note = None
    except (FetchError, ValueError) as exc:
        warnings_note = f"Official FMI warnings could not be checked ({type(exc).__name__})."

    # 6. Best start times over the search window.
    day0 = dt.datetime.combine(start_local.date(), dt.time(0, 0), FINLAND_TZ).timestamp()
    first = max(now.timestamp(), day0)
    last = day0 + req.search_days * 86400
    best = find_best_times(pf, darkness_for, first, last, exclude_ts=start_ts)

    # 7. Checklist.
    w, _ = windows(pf, start_ts)
    temps = det_w["temperature_2m"][w]
    feels = det_w.get("apparent_temperature", det_w["temperature_2m"])[w]
    min_t = float(np.nanmin(temps)) if np.isfinite(temps).any() else None
    max_f = float(np.nanmax(feels)) if np.isfinite(feels).any() else None
    checklist = build_checklist(
        assessment, tt.total_mid_s / 3600, min_t, max_f, snow, req.group_note
    )

    result = _result(
        req,
        route,
        chunks,
        infos,
        tt,
        det,
        ens,
        pf,
        assessment,
        best,
        checklist,
        corrector,
        start_ts,
        now,
        elev_source,
        snow,
        det_w,
        raw_det_w,
    )
    result["official_warnings"] = official
    result["official_warnings_note"] = warnings_note
    return result


def _add_terrain(sites: list[SiteContext], om: OpenMeteo, notes: list[str]) -> None:
    """Terrain features for each weather sample point (same method as the training stations)."""
    from hikesafe.engine.correction.features import ring_points, terrain_from_rings

    rings = [ring_points(s.lat, s.lon) for s in sites]
    try:
        eles = om.elevation([p for r in rings for p in r])
    except FetchError:
        notes.append("Terrain data unavailable: forecast correction skipped, raw forecast used.")
        return
    per = len(rings[0])
    for i, s in enumerate(sites):
        s.terrain = terrain_from_rings(s.lat, s.ele, eles[i * per : (i + 1) * per])


# --- array assembly ----------------------------------------------------------------------------
def _stack_det(det: list[PointForecast]) -> dict[str, np.ndarray]:
    names = set().union(*(d.vars.keys() for d in det))
    return {n: np.vstack([d.get(n) for d in det]) for n in names}


def _stack_ens(
    ens: list[PointEnsemble], groups: list[int], times: np.ndarray
) -> dict[str, np.ndarray]:
    names = set().union(*(e.vars.keys() for e in ens))
    out = {}
    for n in names:
        per_group = []
        for e in ens:
            arr = e.get(n)
            aligned = np.full((arr.shape[0], times.size), np.nan)
            idx = {int(t): i for i, t in enumerate(e.times)}
            for j, t in enumerate(times):
                i = idx.get(int(t))
                if i is not None:
                    aligned[:, j] = arr[:, i]
            per_group.append(aligned)
        out[n] = np.stack([per_group[g] for g in groups])  # (C, M, H)
    return out


def _value_at(pf: PointForecast, name: str, ts: float) -> float | None:
    arr = pf.get(name)
    i = int(np.argmin(np.abs(pf.times - ts)))
    v = arr[i]
    return None if np.isnan(v) else float(v)


# --- result serialisation ------------------------------------------------------------------------
def _iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, FINLAND_TZ).isoformat(timespec="minutes")


def _finding_dict(f: Finding, chunks: list[ChunkInfo]) -> dict:
    d = {
        "code": f.code,
        "label": f.label,
        "level": f.level_name,
        "level_rank": f.level,
        "likelihood": f.likelihood,
        "probability": None if f.probability is None else round(f.probability, 3),
        "hard_stop": f.hard_stop,
        "message": f.message,
        "source": f.source,
        "value": None if f.value is None else round(f.value, 1),
        "value_range": None
        if f.value_low is None
        else [round(f.value_low, 1), round(f.value_high, 1)],
        "unit": f.unit,
        "time_from": None if f.time_from is None else _iso(f.time_from),
        "time_to": None if f.time_to is None else _iso(f.time_to),
        "km_from": round(chunks[f.chunks[0]].dist_from_km, 1) if f.chunks else None,
        "km_to": round(chunks[f.chunks[-1]].dist_to_km, 1) if f.chunks else None,
    }
    return d


def _assessment_dict(a: Assessment, chunks: list[ChunkInfo]) -> dict:
    dl = a.darkness.daylight
    return {
        "verdict": a.verdict,
        "verdict_label": a.verdict_label,
        "reasons": [_finding_dict(f, chunks) for f in a.reasons],
        "findings": [_finding_dict(f, chunks) for f in a.findings],
        "unknowns": a.unknowns,
        "daylight": {
            "kind": dl.kind,
            "civil_dawn": dl.civil_dawn.isoformat(timespec="minutes") if dl.civil_dawn else None,
            "sunrise": dl.sunrise.isoformat(timespec="minutes") if dl.sunrise else None,
            "sunset": dl.sunset.isoformat(timespec="minutes") if dl.sunset else None,
            "civil_dusk": dl.civil_dusk.isoformat(timespec="minutes") if dl.civil_dusk else None,
            "message": a.darkness.message,
            "margin_min": None if a.darkness.margin_s is None else round(a.darkness.margin_s / 60),
        },
    }


def _chunk_levels(pf: PreparedForecast, start_ts: float) -> list[int]:
    """Worst level per chunk at this start (main forecast, or >=20% of ensemble versions)."""
    w, _ = windows(pf, start_ts)
    worst = np.zeros(len(pf.chunks), dtype=int)
    for code, det in pf.det.items():
        worst = np.maximum(worst, np.where(w, det.level, NONE).max(axis=1))
        if pf.ens and code in pf.ens:
            lv = np.where(w[:, None, :], pf.ens[code].level, NONE).max(axis=2)  # (C, M)
            for k in (3, 2, 1):
                hit = (lv >= k).mean(axis=1) >= config.POSSIBLE_P
                worst = np.where(hit, np.maximum(worst, k), worst)
    return [int(x) for x in worst]


def _result(
    req,
    route,
    chunks,
    infos,
    tt,
    det,
    ens,
    pf,
    assessment,
    best,
    checklist,
    corrector,
    start_ts,
    now,
    elev_source,
    snow,
    det_w=None,
    raw_det_w=None,
) -> dict:
    times = pf.times
    levels = _chunk_levels(pf, start_ts)
    # Darkness is not a weather rule, but the map and profile should show where it bites:
    # stretches you may reach after civil dusk (slow-end estimate) are marked too.
    dl = assessment.darkness.daylight
    if not req.night_hike:
        for i, c in enumerate(chunks):
            late = start_ts + tt.late_s[c.end_idx]
            if (
                dl.kind == "polar_night"
                or dl.civil_dusk is not None
                and late > dl.civil_dusk.timestamp()
            ):
                levels[i] = max(levels[i], 3)
            elif dl.civil_dusk is not None and late > dl.civil_dusk.timestamp() - 1800:
                levels[i] = max(levels[i], 2)
    chunk_rows = []
    for i, (c, info) in enumerate(zip(chunks, infos, strict=True)):
        p = route.points[c.sample_idx]
        mid_ts = start_ts + (tt.mid_s[c.start_idx] + tt.mid_s[c.end_idx]) / 2
        h = int(np.argmin(np.abs(times - mid_ts)))

        def val(src, k, i=i, h=h):
            arr = src.get(k) if src is not None else None
            if arr is None:
                arr = det[i].get(k)[None, :].repeat(len(chunks), axis=0)
            v = arr[i, h]
            return None if np.isnan(v) else round(float(v), 1)

        keys = (
            "temperature_2m",
            "apparent_temperature",
            "wind_speed_10m",
            "wind_gusts_10m",
            "precipitation",
            "visibility",
            "weather_code",
            "snow_depth",
        )
        wx = {k: val(det_w, k) for k in keys}  # what the rules saw (corrected when the model is on)
        wx_raw = None
        if corrector.info.active and raw_det_w is not None:
            wx_raw = {
                k: val(raw_det_w, k) for k in ("temperature_2m", "wind_speed_10m", "wind_gusts_10m")
            }
        chunk_rows.append(
            {
                "km_from": round(info.dist_from_km, 2),
                "km_to": round(info.dist_to_km, 2),
                "lat": p.lat,
                "lon": p.lon,
                "ele": round(p.ele),
                "exposed": c.exposed,
                "name": info.name,
                "eta_early": _iso(start_ts + tt.early_s[c.start_idx]),
                "eta_mid": _iso(mid_ts),
                "eta_late": _iso(start_ts + tt.late_s[c.end_idx]),
                "level": LEVEL_NAMES[levels[i]],
                "level_rank": levels[i],
                "weather": wx,
                "weather_raw": wx_raw,
            }
        )

    best_rows = [
        {
            "start": _iso(c.start_ts),
            "label": local_label(c.start_ts),
            "verdict": c.assessment.verdict,
            "verdict_label": c.assessment.verdict_label,
            "tradeoff": tradeoff_text(c, assessment),
            "top_reason": c.assessment.reasons[0].message if c.assessment.reasons else None,
        }
        for c in best.candidates
    ]
    fetched = [d.fetched_at for d in det] + ([e.fetched_at for e in ens] if ens else [])
    return {
        "route": {
            "name": route.name,
            "source": route.source,
            "length_km": round(route.length_m / 1000, 2),
            "ascent_m": round(route.ascent_m),
            "max_ele": round(route.max_ele or 0),
            "exposed_km": round(
                sum(
                    (b.dist_m - a.dist_m)
                    for a, b in zip(route.points, route.points[1:], strict=False)
                    if a.exposed
                )
                / 1000,
                1,
            ),
            "labels": [
                {"name": p.name, "lat": p.lat, "lon": p.lon, "km": round(p.dist_m / 1000, 2)}
                for p in route.points
                if p.name
            ],
            "points": [
                [round(p.lat, 5), round(p.lon, 5), round(p.ele), round(p.dist_m)]
                for p in route.points
            ],
        },
        "timetable": {
            "start": _iso(start_ts),
            "start_label": local_label(int(start_ts)),
            "end_early": _iso(start_ts + tt.early_s[-1]),
            "end_mid": _iso(start_ts + tt.total_mid_s),
            "end_late": _iso(start_ts + tt.total_late_s),
            "end_label": f"{hhmm(int(start_ts + tt.early_s[-1]))}-{hhmm(int(start_ts + tt.total_late_s))}",
            "moving_h": round(tt.moving_s / 3600, 2),
            "break_h": round(tt.break_s / 3600, 2),
            "pace": req.pace,
            "snow_factor": tt.snow_factor,
            "snow_depth_m": snow,
        },
        "chunks": chunk_rows,
        "assessment": _assessment_dict(assessment, infos),
        "best_times": {"options": best_rows, "searched": best.searched, "message": best.message},
        "checklist": [{"item": c.item, "reason": c.reason} for c in checklist],
        "correction": {
            "active": corrector.info.active,
            "name": corrector.info.name,
            "version": corrector.info.version,
            "note": corrector.info.note,
            "low_confidence_sites": corrector.info.low_confidence_sites,
        },
        "sources": [
            {
                "name": "Open-Meteo forecast",
                "detail": f"model {det[0].model}, height-adjusted per point",
                "licence": "CC BY 4.0",
                "fetched_at": _iso(min(d.fetched_at for d in det)),
            },
            *(
                [
                    {
                        "name": "Open-Meteo ensemble",
                        "detail": f"{ens[0].model}, {ens[0].n_members} versions",
                        "licence": "CC BY 4.0",
                        "fetched_at": _iso(min(e.fetched_at for e in ens)),
                    }
                ]
                if ens
                else []
            ),
            {
                "name": "Terrain elevation",
                "detail": elev_source,
                "licence": "Copernicus / CC BY 4.0",
                "fetched_at": None,
            },
            {
                "name": "Daylight",
                "detail": "civil twilight calculated locally (astral)",
                "licence": "Apache 2.0",
                "fetched_at": None,
            },
        ],
        "data_age_min": round((now.timestamp() - min(fetched)) / 60),
        "generated_at": now.astimezone(FINLAND_TZ).isoformat(timespec="minutes"),
        "disclaimer": (
            "Planning aid, not a safety guarantee. Forecasts can be wrong and change. "
            "Check FMI warnings and local conditions before you go."
        ),
    }

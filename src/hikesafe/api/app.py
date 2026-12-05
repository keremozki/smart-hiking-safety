"""FastAPI app: a thin layer over the engine.

Run:  uv run uvicorn hikesafe.api.app:app --reload
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

from hikesafe.api.presets import attribution, list_presets, preset_points
from hikesafe.engine.correction.loader import load_corrector
from hikesafe.engine.hazards.darkness import FINLAND_TZ
from hikesafe.engine.pipeline import AnalysisError, AnalysisRequest, analyse
from hikesafe.engine.route.gpx import GpxError, parse_gpx
from hikesafe.engine.route.model import RoutePoint
from hikesafe.engine.weather.fetcher import Fetcher, FetchError
from hikesafe.engine.weather.openmeteo import OpenMeteo

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("HIKESAFE_DATA", ROOT / "data"))
# Each location can be overridden: on Cloud Functions only /tmp is writable, while the model
# and demo snapshots ship read-only inside the deployed package.
REPLAY = Path(os.environ.get("HIKESAFE_REPLAY", DATA / "replay"))
CACHE = Path(os.environ.get("HIKESAFE_CACHE", DATA / "cache.sqlite"))
MODELS = Path(os.environ.get("HIKESAFE_MODELS", DATA / "models"))
# Public deployments: no recording of new snapshots (protects disk and the shared weather quota).
READ_ONLY = os.environ.get("HIKESAFE_READ_ONLY") == "1"
WEB_DIST = ROOT / "web" / "dist"

app = FastAPI(title="Smart Hiking Safety System", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_live = OpenMeteo(Fetcher("live", cache_path=CACHE))
_corrector = load_corrector(MODELS)


# --- request models ------------------------------------------------------------------------------
class RouteIn(BaseModel):
    preset_id: str | None = None
    gpx: str | None = Field(default=None, max_length=5_000_000)
    points: list[tuple[float, float]] | None = Field(default=None, max_length=20_000)
    name: str | None = Field(default=None, max_length=120)

    @model_validator(mode="after")
    def exactly_one(self):
        given = [x is not None for x in (self.preset_id, self.gpx, self.points)]
        if sum(given) != 1:
            raise ValueError("Give exactly one of preset_id, gpx or points.")
        return self


class AnalyseIn(BaseModel):
    route: RouteIn
    start: dt.datetime
    pace: Literal["slower", "average", "faster"] = "average"
    break_min_per_hour: float = Field(default=10.0, ge=0, le=60)
    night_hike: bool = False
    search_days: int = Field(default=5, ge=1, le=14)
    group_note: str | None = Field(default=None, max_length=200)
    use_correction: bool = True
    snapshot_id: str | None = None

    @field_validator("start")
    @classmethod
    def assume_finnish_time(cls, v: dt.datetime) -> dt.datetime:
        return v.replace(tzinfo=FINLAND_TZ) if v.tzinfo is None else v


class SnapshotIn(BaseModel):
    title: str = Field(max_length=120)
    request: AnalyseIn


# --- helpers -------------------------------------------------------------------------------------
def _route(r: RouteIn) -> tuple[str, list[RoutePoint], str]:
    if r.preset_id:
        try:
            name, pts = preset_points(r.preset_id)
        except KeyError:
            raise HTTPException(404, f"Unknown preset '{r.preset_id}'.") from None
        return name, pts, "preset"
    if r.gpx:
        try:
            name, pts = parse_gpx(r.gpx)
        except GpxError as exc:
            raise HTTPException(400, str(exc)) from None
        return r.name or name, pts, "gpx"
    assert r.points is not None
    if len(r.points) < 2:
        raise HTTPException(400, "Draw at least two points.")
    return r.name or "Drawn route", [RoutePoint(lat, lon) for lat, lon in r.points], "drawn"


def _snapshot_dir(snapshot_id: str) -> Path:
    if not re.fullmatch(r"[a-z0-9-]{1,64}", snapshot_id):
        raise HTTPException(400, "Bad snapshot id.")
    d = REPLAY / snapshot_id
    if not (d / "manifest.json").exists():
        raise HTTPException(404, f"Unknown snapshot '{snapshot_id}'.")
    return d


def _run(body: AnalyseIn, om: OpenMeteo, now: dt.datetime | None) -> dict:
    name, pts, source = _route(body.route)
    req = AnalysisRequest(
        name=name,
        points=pts,
        start=body.start,
        source=source,
        pace=body.pace,
        break_min_per_hour=body.break_min_per_hour,
        night_hike=body.night_hike,
        search_days=body.search_days,
        group_note=body.group_note,
        use_correction=body.use_correction,
    )
    try:
        return analyse(req, om, _corrector, now=now)
    except AnalysisError as exc:
        raise HTTPException(400, str(exc)) from None
    except FetchError as exc:
        raise HTTPException(502, str(exc)) from None


# --- routes ----------------------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "correction": _corrector.info.name, "read_only": READ_ONLY}


@app.get("/api/presets")
def presets() -> dict:
    return {"routes": list_presets(), "attribution": attribution()}


@app.get("/api/geocode")
def geocode(q: str) -> dict:
    if len(q.strip()) < 2:
        return {"results": []}
    try:
        return {"results": _live.geocode(q.strip())}
    except FetchError as exc:
        raise HTTPException(502, str(exc)) from None


@app.post("/api/analyse")
def analyse_route(body: AnalyseIn) -> dict:
    if body.snapshot_id:
        d = _snapshot_dir(body.snapshot_id)
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        om = OpenMeteo(Fetcher("replay", snapshot_dir=d))
        result = _run(body, om, dt.datetime.fromisoformat(manifest["now"]))
        result["replay"] = {
            "id": body.snapshot_id,
            "title": manifest["title"],
            "recorded_at": manifest["now"],
        }
        return result
    return _run(body, _live, None)


@app.get("/api/snapshots")
def snapshots() -> dict:
    out = []
    if REPLAY.exists():
        for m in sorted(REPLAY.glob("*/manifest.json")):
            data = json.loads(m.read_text(encoding="utf-8"))
            out.append({k: data[k] for k in ("id", "title", "now")} | {"request": data["request"]})
    return {"snapshots": out}


@app.post("/api/snapshots")
def record_snapshot(body: SnapshotIn) -> dict:
    """Run a live analysis and save every response, so it can be replayed offline later."""
    if READ_ONLY:
        raise HTTPException(403, "Saving new demo data is turned off on the public site.")
    slug = re.sub(r"[^a-z0-9]+", "-", body.title.lower()).strip("-")[:40] or "snapshot"
    snap_id = f"{slug}-{uuid.uuid4().hex[:6]}"
    d = REPLAY / snap_id
    now = dt.datetime.now(dt.UTC)
    om = OpenMeteo(Fetcher("record", cache_path=CACHE, snapshot_dir=d))
    req = body.request.model_copy(update={"snapshot_id": None})
    result = _run(req, om, now)
    manifest = {
        "id": snap_id,
        "title": body.title,
        "now": now.isoformat(),
        "request": json.loads(req.model_dump_json()),
    }
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    result["replay"] = {"id": snap_id, "title": body.title, "recorded_at": manifest["now"]}
    return result


# --- built frontend (production) -----------------------------------------------------------------
if WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str) -> FileResponse:
        target = WEB_DIST / path
        if path and target.is_file():
            return FileResponse(target)
        return FileResponse(WEB_DIST / "index.html")

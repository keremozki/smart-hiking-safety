"""Preset routes built from OpenStreetMap by scripts/build_presets.py."""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

from hikesafe.engine.geo import haversine_m
from hikesafe.engine.route.model import RoutePoint


@lru_cache(maxsize=1)
def _load() -> dict:
    text = resources.files("hikesafe.data").joinpath("presets.json").read_text(encoding="utf-8")
    return json.loads(text)


def list_presets() -> list[dict]:
    return [
        {k: r[k] for k in ("id", "name", "area", "description", "length_km")}
        | {"preview": r["points"][:: max(1, len(r["points"]) // 150)]}
        for r in _load()["routes"]
    ]


def attribution() -> str:
    return _load()["attribution"]


def preset_points(preset_id: str) -> tuple[str, list[RoutePoint]]:
    route = next((r for r in _load()["routes"] if r["id"] == preset_id), None)
    if route is None:
        raise KeyError(preset_id)
    pts = [RoutePoint(lat, lon) for lat, lon in route["points"]]
    for label in route["labels"]:
        nearest = min(pts, key=lambda p, lb=label: haversine_m(p.lat, p.lon, lb["lat"], lb["lon"]))
        nearest.name = label["name"]
    return route["name"], pts

"""GPX parsing: tracks first, then routes, then waypoints-as-line."""

from __future__ import annotations

import gpxpy

from hikesafe.engine.route.model import RoutePoint


class GpxError(ValueError):
    pass


def parse_gpx(text: str) -> tuple[str, list[RoutePoint]]:
    try:
        gpx = gpxpy.parse(text)
    except Exception as exc:  # gpxpy raises several exception types
        raise GpxError(f"Could not read the GPX file: {exc}") from exc

    points: list[RoutePoint] = []
    name = gpx.name or ""
    for track in gpx.tracks:
        name = name or (track.name or "")
        for segment in track.segments:
            points += [RoutePoint(p.latitude, p.longitude, p.elevation) for p in segment.points]
    if not points:
        for route in gpx.routes:
            name = name or (route.name or "")
            points += [RoutePoint(p.latitude, p.longitude, p.elevation) for p in route.points]
    if not points and len(gpx.waypoints) >= 2:
        points = [
            RoutePoint(p.latitude, p.longitude, p.elevation, name=p.name) for p in gpx.waypoints
        ]
    if len(points) < 2:
        raise GpxError("The GPX file has no track or route with at least two points.")
    return name or "Uploaded route", points

"""Official FMI weather warnings (CAP), matched to the route and the hike's time window.

Shown separately from the app's own assessment: they are FMI's words, not our rules.
Source: https://alerts.fmi.fi/cap/feed/atom_en-GB.xml (FMI open data, CC BY 4.0).
"""

from __future__ import annotations

import datetime as dt
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from hikesafe.engine.weather.fetcher import Fetcher

FEED_URL = "https://alerts.fmi.fi/cap/feed/atom_en-GB.xml"
ATOM = "{http://www.w3.org/2005/Atom}"
CAP = "{urn:oasis:names:tc:emergency:cap:1.2}"


@dataclass
class Warning:
    headline: str
    event: str
    severity: str
    onset: dt.datetime
    expires: dt.datetime
    description: str
    areas: list[str]
    polygons: list[list[tuple[float, float]]]


def parse_feed(xml_text: str) -> list[Warning]:
    root = ET.fromstring(xml_text)
    out: list[Warning] = []
    for entry in root.iter(f"{ATOM}entry"):
        alert = entry.find(f".//{CAP}alert")
        if alert is None or alert.findtext(f"{CAP}msgType") == "Cancel":
            continue
        infos = alert.findall(f"{CAP}info")
        info = next(
            (i for i in infos if i.findtext(f"{CAP}language") == "en-GB"),
            infos[0] if infos else None,
        )
        if info is None or info.findtext(f"{CAP}category") not in (None, "Met"):
            continue
        onset = info.findtext(f"{CAP}onset") or info.findtext(f"{CAP}effective")
        expires = info.findtext(f"{CAP}expires")
        if not onset or not expires:
            continue
        polygons, areas = [], []
        for area in info.findall(f"{CAP}area"):
            areas.append(area.findtext(f"{CAP}areaDesc") or "")
            for poly in area.findall(f"{CAP}polygon"):
                pts = []
                for pair in (poly.text or "").split():
                    lat, lon = pair.split(",")
                    pts.append((float(lat), float(lon)))
                if len(pts) >= 3:
                    polygons.append(pts)
        out.append(
            Warning(
                headline=info.findtext(f"{CAP}headline") or entry.findtext(f"{ATOM}title") or "",
                event=info.findtext(f"{CAP}event") or "",
                severity=info.findtext(f"{CAP}severity") or "",
                onset=dt.datetime.fromisoformat(onset),
                expires=dt.datetime.fromisoformat(expires),
                description=info.findtext(f"{CAP}description") or "",
                areas=areas,
                polygons=polygons,
            )
        )
    return out


def point_in_polygon(lat: float, lon: float, poly: list[tuple[float, float]]) -> bool:
    """Ray casting; fine for warning areas (no antimeridian issues in Finland)."""
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        yi, xi = poly[i]
        yj, xj = poly[j]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def relevant(
    warnings: list[Warning], points: list[tuple[float, float]], start: dt.datetime, end: dt.datetime
) -> list[Warning]:
    """Warnings whose area covers any route point and whose time overlaps the hike."""
    hits = []
    for w in warnings:
        if w.expires <= start or w.onset >= end:
            continue
        if any(point_in_polygon(lat, lon, poly) for poly in w.polygons for lat, lon in points):
            hits.append(w)
    return hits


def fetch_warnings(fetcher: Fetcher) -> list[Warning]:
    return parse_feed(fetcher.get_text(FEED_URL).data)

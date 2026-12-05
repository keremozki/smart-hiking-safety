"""Route data types and processing: resampling, exposure, weather sample chunks."""

from __future__ import annotations

from dataclasses import dataclass, field

from hikesafe.engine import config
from hikesafe.engine.geo import haversine_m, interpolate


@dataclass
class RoutePoint:
    lat: float
    lon: float
    ele: float | None = None  # metres; filled from the terrain model if missing
    dist_m: float = 0.0  # cumulative distance from the start
    exposed: bool = False
    name: str | None = None  # optional label (summit, hut, end)


@dataclass
class Route:
    name: str
    points: list[RoutePoint]
    source: str = "custom"  # gpx | drawn | preset
    labels: dict[int, str] = field(default_factory=dict)

    @property
    def length_m(self) -> float:
        return self.points[-1].dist_m if self.points else 0.0

    @property
    def ascent_m(self) -> float:
        up = 0.0
        for a, b in zip(self.points, self.points[1:], strict=False):
            if a.ele is not None and b.ele is not None and b.ele > a.ele:
                up += b.ele - a.ele
        return up

    @property
    def max_ele(self) -> float | None:
        eles = [p.ele for p in self.points if p.ele is not None]
        return max(eles) if eles else None


def with_distances(points: list[RoutePoint]) -> list[RoutePoint]:
    total = 0.0
    for i, p in enumerate(points):
        if i:
            prev = points[i - 1]
            total += haversine_m(prev.lat, prev.lon, p.lat, p.lon)
        p.dist_m = total
    return points


def resample(points: list[RoutePoint], step_m: float = config.RESAMPLE_STEP_M) -> list[RoutePoint]:
    """Return points spaced every `step_m` along the line, always keeping the final point.

    Elevation is interpolated when both neighbours have it; otherwise left as None so the
    terrain model fills it in. Named points (summits, huts) are carried to the nearest sample.
    """
    if len(points) < 2:
        raise ValueError("A route needs at least two points.")
    pts = with_distances([RoutePoint(p.lat, p.lon, p.ele, 0.0, False, p.name) for p in points])
    total = pts[-1].dist_m
    if total <= 0:
        raise ValueError("Route has zero length.")

    out: list[RoutePoint] = []
    seg = 0
    d = 0.0
    while d < total:
        while pts[seg + 1].dist_m < d:
            seg += 1
        a, b = pts[seg], pts[seg + 1]
        span = b.dist_m - a.dist_m
        f = 0.0 if span == 0 else (d - a.dist_m) / span
        lat, lon = interpolate(a.lat, a.lon, b.lat, b.lon, f)
        ele = None
        if a.ele is not None and b.ele is not None:
            ele = a.ele + (b.ele - a.ele) * f
        out.append(RoutePoint(lat, lon, ele, d))
        d += step_m
    last = pts[-1]
    out.append(RoutePoint(last.lat, last.lon, last.ele, total))

    for p in pts:
        if p.name:
            nearest = min(out, key=lambda q, p=p: abs(q.dist_m - p.dist_m))
            nearest.name = nearest.name or p.name
    return out


def mark_exposure(points: list[RoutePoint]) -> None:
    """v1 exposure: above the estimated tree line = exposed. A documented simplification."""
    for p in points:
        p.exposed = p.ele is not None and p.ele >= config.treeline_m(p.lat)


@dataclass
class SampleChunk:
    """A run of consecutive route points that share one weather sample point."""

    start_idx: int
    end_idx: int  # inclusive
    sample_idx: int  # index of the representative (highest) point
    exposed: bool  # any point in the chunk exposed


def make_chunks(
    points: list[RoutePoint],
    max_dist_m: float = config.SAMPLE_MAX_DIST_M,
    max_ele_diff_m: float = config.SAMPLE_MAX_ELE_DIFF_M,
    max_count: int = config.SAMPLE_MAX_COUNT,
) -> list[SampleChunk]:
    """Split the route into chunks; widen the distance limit until the count fits `max_count`."""
    limit = max_dist_m
    while True:
        chunks = _chunk_once(points, limit, max_ele_diff_m)
        if len(chunks) <= max_count:
            return chunks
        limit *= 1.4
        max_ele_diff_m *= 1.4


def _chunk_once(points: list[RoutePoint], max_dist: float, max_ele: float) -> list[SampleChunk]:
    chunks: list[SampleChunk] = []
    start = 0
    for i in range(1, len(points) + 1):
        end_here = i == len(points)
        if not end_here:
            anchor, p = points[start], points[i]
            far = p.dist_m - anchor.dist_m > max_dist
            climb = (
                anchor.ele is not None and p.ele is not None and abs(p.ele - anchor.ele) > max_ele
            )
            if not (far or climb):
                continue
        seg = points[start:i]
        best = max(
            range(len(seg)), key=lambda k, seg=seg: seg[k].ele if seg[k].ele is not None else -1e9
        )
        chunks.append(SampleChunk(start, i - 1, start + best, any(p.exposed for p in seg)))
        start = i
    return chunks


def coarse_groups(
    chunks: list[SampleChunk], max_count: int = config.ENSEMBLE_MAX_COUNT
) -> list[int]:
    """Map each fine chunk to a coarse ensemble group (returns group id per chunk)."""
    n = len(chunks)
    if n <= max_count:
        return list(range(n))
    size = n / max_count
    return [min(int(i / size), max_count - 1) for i in range(n)]

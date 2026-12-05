"""Walking timetable: Tobler's hiking function + pace setting + breaks + arrival ranges."""

from __future__ import annotations

import math
from dataclasses import dataclass

from hikesafe.engine import config
from hikesafe.engine.route.model import RoutePoint


def tobler_kmh(slope: float) -> float:
    """Tobler (1993) on-trail walking speed for a slope given as rise/run."""
    return 6.0 * math.exp(-3.5 * abs(slope + 0.05))


def snow_factor(snow_depth_m: float | None) -> float:
    if snow_depth_m is None:
        return 1.0
    for min_depth, factor in config.SNOW_SPEED_FACTORS:
        if snow_depth_m >= min_depth:
            return factor
    return 1.0


@dataclass
class Timetable:
    """Seconds since start, per route point."""

    mid_s: list[float]
    early_s: list[float]
    late_s: list[float]
    moving_s: float
    break_s: float
    snow_factor: float

    @property
    def total_mid_s(self) -> float:
        return self.mid_s[-1]

    @property
    def total_late_s(self) -> float:
        return self.late_s[-1]


def build_timetable(
    points: list[RoutePoint],
    pace: str = "average",
    break_min_per_hour: float = config.DEFAULT_BREAK_MIN_PER_HOUR,
    snow_depth_m: float | None = None,
) -> Timetable:
    """Elapsed time to each point. Breaks are spread evenly over moving time.

    The range grows with elapsed time: early = mid - 10%, late = mid + 15% (PROVISIONAL).
    """
    if pace not in config.PACE_FACTORS:
        raise ValueError(f"Unknown pace '{pace}'. Use one of {sorted(config.PACE_FACTORS)}.")
    factor = config.PACE_FACTORS[pace] * snow_factor(snow_depth_m)
    break_ratio = max(break_min_per_hour, 0.0) / 60.0

    moving = 0.0
    mid = [0.0]
    moving_at = [0.0]
    for a, b in zip(points, points[1:], strict=False):
        run = b.dist_m - a.dist_m
        if run <= 0:
            mid.append(mid[-1])
            moving_at.append(moving)
            continue
        rise = (b.ele - a.ele) if (a.ele is not None and b.ele is not None) else 0.0
        speed_ms = tobler_kmh(rise / run) * factor / 3.6
        moving += run / speed_ms
        moving_at.append(moving)
        mid.append(moving * (1 + break_ratio))

    early = [m - config.ETA_EARLY_FRACTION * m for m in mid]
    late = [m + config.ETA_LATE_FRACTION * m for m in mid]
    return Timetable(
        mid, early, late, moving, moving * break_ratio, factor / config.PACE_FACTORS[pace]
    )

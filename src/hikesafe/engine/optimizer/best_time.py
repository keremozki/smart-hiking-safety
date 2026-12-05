"""Best-time finder: slide the start time across the forecast and rank the candidates.

Candidates with a likely hard stop are removed. The rest are ranked by:
verdict -> worst hazard level -> total hazard probability -> daylight margin -> comfort.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from hikesafe.engine import config
from hikesafe.engine.assess.assessment import Assessment, PreparedForecast, evaluate, windows
from hikesafe.engine.hazards.darkness import FINLAND_TZ, DarknessResult
from hikesafe.engine.hazards.rules import LEVEL_NAMES, NONE


@dataclass
class Candidate:
    start_ts: int
    assessment: Assessment
    score: tuple
    precip_mm: float
    min_temp: float | None

    @property
    def max_level(self) -> int:
        return max((f.level for f in self.assessment.findings), default=NONE)


@dataclass
class BestTimes:
    candidates: list[Candidate]  # top N, best first
    searched: int
    message: str | None  # set when nothing suitable was found


def _score(a: Assessment, precip: float, min_temp: float | None) -> tuple:
    prob = sum(
        (f.probability or (1.0 if f.likelihood == "likely" else 0.5)) * f.level for f in a.findings
    )
    margin = a.darkness.margin_s if a.darkness.margin_s is not None else 0.0
    cold_penalty = max(0.0, -(min_temp or 0.0) - 10.0)
    return (
        a.verdict_rank,
        max((f.level for f in a.findings), default=NONE),
        round(prob, 2),
        -min(margin, 3 * 3600) // 900,  # quarter hours of daylight margin, capped at 3 h
        round(precip + 0.2 * cold_penalty, 1),
    )


def find_best_times(
    pf: PreparedForecast,
    darkness_for: Callable[[float], DarknessResult],
    first_ts: float,
    last_ts: float,
    exclude_ts: float | None = None,
    top_n: int = config.OPTIMIZER_TOP_N,
) -> BestTimes:
    step = config.OPTIMIZER_STEP_MIN * 60
    start = int(np.ceil(first_ts / step) * step)
    total = float(pf.late_rel.max())
    end = min(last_ts, float(pf.times[-1]) - total)

    scored: list[Candidate] = []
    blockers: dict[str, int] = {}
    searched = 0
    t = start
    while t <= end:
        searched += 1
        a = evaluate(pf, t, darkness_for(t))
        if a.coverage_ok and a.verdict != "dont_go":
            w, _ = windows(pf, t)
            precip = float(pf.precip_det[w].sum() / max(len(pf.chunks), 1))
            temps = pf.temp_det[w]
            temps = temps[~np.isnan(temps)]
            min_temp = float(temps.min()) if temps.size else None
            scored.append(Candidate(int(t), a, _score(a, precip, min_temp), precip, min_temp))
        elif a.verdict == "dont_go":
            for f in a.findings:
                if f.hard_stop:
                    blockers[f.label] = blockers.get(f.label, 0) + 1
        t += step

    scored.sort(key=lambda c: (c.score, c.start_ts))
    picked: list[Candidate] = []
    for c in scored:
        if exclude_ts is not None and abs(c.start_ts - exclude_ts) < 3600:
            continue
        if all(abs(c.start_ts - p.start_ts) >= 3 * 3600 for p in picked):
            picked.append(c)
        if len(picked) == top_n:
            break

    message = None
    if not picked:
        message = "No suitable start time in the searched period."
        if blockers:
            main = max(blockers, key=blockers.get)
            share = blockers[main] / max(searched, 1)
            message += f" Main reason: {main.lower()} ({share * 100:.0f}% of start times)."
            if main == "Darkness":
                message += " The hike is too long for the available daylight; shorten or split it."
        if searched == 0:
            message = "The forecast does not reach far enough to search other start times."
    return BestTimes(picked, searched, message)


def tradeoff_text(best: Candidate, current: Assessment) -> str:
    """Plain-language comparison of a candidate against the user's chosen start."""
    parts: list[str] = []
    cur = {f.code: f for f in current.findings}
    new = {f.code: f for f in best.assessment.findings}
    for code, f in cur.items():
        g = new.get(code)
        after = LEVEL_NAMES[g.level] if g else "none"
        if g is None or g.level < f.level:
            parts.append(f"{f.label.lower()}: {LEVEL_NAMES[f.level]} -> {after}")
    for code, g in new.items():
        if code not in cur and g.level >= 2:
            parts.append(f"but {g.label.lower()}: none -> {LEVEL_NAMES[g.level]}")
    m_new, m_cur = best.assessment.darkness.margin_s, current.darkness.margin_s
    if m_new is not None:
        h, mins = divmod(int(max(m_new, 0)) // 60, 60)
        if m_cur is None or m_new - m_cur >= 900:
            parts.append(
                f"finish {h} h {mins:02d} min before dark" if m_new > 0 else "finish after dark"
            )
    if not parts:
        parts.append("similar conditions")
    text = "; ".join(parts[:4])
    return text[0].upper() + text[1:] + "."


def local_label(ts: int) -> str:
    d = dt.datetime.fromtimestamp(ts, FINLAND_TZ)
    return d.strftime("%a %d %b, %H:%M")

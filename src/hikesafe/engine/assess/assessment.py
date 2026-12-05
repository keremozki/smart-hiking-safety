"""Turn rule outputs + arrival windows into findings, probabilities and a verdict.

Shapes: C = route chunks (weather sample points), M = ensemble members, H = hours.
Rule outputs are computed once for the whole forecast; each start time only changes the
arrival windows, so the best-time finder can re-evaluate hundreds of start times cheaply.
"""

from __future__ import annotations

import datetime as dt
import warnings
from dataclasses import dataclass, field

import numpy as np

from hikesafe.engine import config
from hikesafe.engine.hazards.darkness import FINLAND_TZ, DarknessResult
from hikesafe.engine.hazards.rules import (
    ADVISORY,
    CAUTION,
    DANGER,
    HAZARDS,
    LEVEL_NAMES,
    NONE,
    HazardSpec,
    RuleOutput,
)

# Hazards whose driving value means the same thing in every ensemble version (a range is useful).
RANGE_HAZARDS = {"wind", "cold", "heat"}

LIKELIHOOD_ORDER = {"unlikely": 1, "possible": 2, "likely": 3}

VERDICTS = {
    "dont_go": ("Don't go", 3),
    "reconsider": ("Reconsider", 2),
    "care": ("Go with care", 1),
    "good": ("Good conditions", 0),
}


def likelihood_of(p: float | None, det_hit: bool) -> str | None:
    """Ensemble probability -> words. A hit in the high-resolution forecast is at least 'possible'.

    Without an ensemble, a deterministic hit is reported as 'likely' (conservative).
    """
    if p is None:
        return "likely" if det_hit else None
    word = None
    if p >= config.LIKELY_P:
        word = "likely"
    elif p >= config.POSSIBLE_P:
        word = "possible"
    elif p >= config.UNLIKELY_P:
        word = "unlikely"
    if det_hit and (word is None or LIKELIHOOD_ORDER[word] < LIKELIHOOD_ORDER["possible"]):
        word = "possible"
    return word


@dataclass
class Finding:
    code: str
    label: str
    level: int
    likelihood: str | None  # likely / possible / unlikely; None for calculated (darkness)
    probability: float | None
    hard_stop: bool
    hard_likelihood: str | None
    message: str
    source: str
    chunks: list[int] = field(default_factory=list)
    time_from: int | None = None
    time_to: int | None = None
    value: float | None = None
    value_low: float | None = None
    value_high: float | None = None
    unit: str = ""

    @property
    def level_name(self) -> str:
        return LEVEL_NAMES[self.level]


@dataclass
class Assessment:
    verdict: str
    verdict_label: str
    reasons: list[Finding]
    findings: list[Finding]
    unknowns: list[str]
    darkness: DarknessResult
    coverage_ok: bool

    @property
    def verdict_rank(self) -> int:
        return VERDICTS[self.verdict][1]


@dataclass
class ChunkInfo:
    dist_from_km: float
    dist_to_km: float
    name: str | None
    exposed: bool


@dataclass
class PreparedForecast:
    """Everything the evaluation needs that does not depend on the start time."""

    times: np.ndarray  # (H,)
    det: dict[str, RuleOutput]  # (C, H)
    ens: dict[str, RuleOutput] | None  # (C, M, H)
    chunks: list[ChunkInfo]
    early_rel: np.ndarray  # (C,) seconds from start to the chunk's first point, early estimate
    late_rel: np.ndarray  # (C,) seconds from start to the chunk's last point, late estimate
    precip_det: np.ndarray  # (C, H) for comfort ranking
    temp_det: np.ndarray  # (C, H)


def prepare(
    times: np.ndarray,
    det_weather: dict[str, np.ndarray],
    ens_weather: dict[str, np.ndarray] | None,
    exposed: np.ndarray,
    chunks: list[ChunkInfo],
    early_rel: np.ndarray,
    late_rel: np.ndarray,
) -> PreparedForecast:
    exp_det = exposed[:, None]
    det = {h.code: h.fn(det_weather, exp_det) for h in HAZARDS if _has_inputs(h, det_weather)}
    ens = None
    if ens_weather is not None:
        exp_ens = exposed[:, None, None]
        ens = {h.code: h.fn(ens_weather, exp_ens) for h in HAZARDS if _has_inputs(h, ens_weather)}
    return PreparedForecast(
        times,
        det,
        ens,
        chunks,
        early_rel,
        late_rel,
        np.nan_to_num(det_weather["precipitation"]),
        det_weather["temperature_2m"],
    )


_REQUIRED = {
    "thunderstorm": "weather_code",
    "wind": "wind_gusts_10m",
    "cold": "temperature_2m",
    "wet_cold": "temperature_2m",
    "ice": "weather_code",
    "visibility": "visibility",
    "heat": "temperature_2m",
}


def _has_inputs(h: HazardSpec, weather: dict[str, np.ndarray]) -> bool:
    return _REQUIRED[h.code] in weather


def windows(pf: PreparedForecast, start_ts: float) -> tuple[np.ndarray, bool]:
    """(C, H) mask of forecast hours each chunk may be walked in, and whether all are covered."""
    a = start_ts + pf.early_rel[:, None] - 1800
    b = start_ts + pf.late_rel[:, None] + 1800
    w = (pf.times[None, :] >= a) & (pf.times[None, :] <= b)
    covered = bool(pf.times[0] <= start_ts + 1800 and pf.times[-1] >= start_ts + pf.late_rel.max())
    return w, covered


def evaluate(pf: PreparedForecast, start_ts: float, darkness: DarknessResult) -> Assessment:
    w, covered = windows(pf, start_ts)
    findings: list[Finding] = []
    unknowns: list[str] = []
    if not covered:
        unknowns.append("The forecast does not cover the whole hike; later hours are unchecked.")

    for spec in HAZARDS:
        det = pf.det.get(spec.code)
        if det is None:
            unknowns.append(f"No forecast data for {spec.label.lower()}.")
            continue
        ens = pf.ens.get(spec.code) if pf.ens else None
        f = _evaluate_hazard(spec, det, ens, w, pf)
        if f == "unknown":
            unknowns.append(f"Forecast data missing for {spec.label.lower()} on this route.")
        elif f is not None:
            findings.append(f)

    if darkness.level > NONE:
        findings.append(
            Finding(
                "darkness",
                "Darkness",
                darkness.level,
                None,
                None,
                darkness.hard,
                "likely" if darkness.hard else None,
                darkness.message,
                "Civil twilight calculated with astral (sun 6 deg below horizon).",
            )
        )

    findings.sort(key=lambda f: (-f.level, -LIKELIHOOD_ORDER.get(f.likelihood or "likely", 3)))
    verdict = decide(findings, unknowns)
    return Assessment(
        verdict, VERDICTS[verdict][0], findings[:3], findings, unknowns, darkness, covered
    )


def decide(findings: list[Finding], unknowns: list[str]) -> str:
    """The verdict table (plan section 4.6). Missing data never allows 'Good conditions'."""

    def lk(f: Finding, hard: bool = False) -> int:
        word = f.hard_likelihood if hard else f.likelihood
        return LIKELIHOOD_ORDER.get(word or "likely", 3)

    hard = [f for f in findings if f.hard_stop and f.level == DANGER]
    dangers = [f for f in findings if f.level == DANGER]
    cautions = [f for f in findings if f.level == CAUTION]
    if any(lk(f, True) >= 3 for f in hard):
        return "dont_go"
    if any(lk(f, True) >= 2 for f in hard) or any(lk(f) >= 3 for f in dangers):
        return "reconsider"
    if dangers or any(lk(f) >= 2 for f in cautions) or unknowns:
        return "care"
    return "good"


def _evaluate_hazard(
    spec: HazardSpec, det: RuleOutput, ens: RuleOutput | None, w: np.ndarray, pf: PreparedForecast
) -> Finding | str | None:
    n_cells = w.sum()
    if n_cells == 0:
        return None
    if (det.unknown & w).sum() / n_cells > 0.5:
        return "unknown"

    det_lvl = np.where(w, det.level, NONE)
    det_level_c = det_lvl.max(axis=1)
    det_max = int(det_level_c.max())

    p_level = None
    p_hard = None
    ens_level = NONE
    if ens is not None:
        we = w[:, None, :]
        ens_lvl = np.where(we, ens.level, NONE)
        member_max = ens_lvl.max(axis=(0, 2))
        p_level = {k: float((member_max >= k).mean()) for k in (ADVISORY, CAUTION, DANGER)}
        p_hard = float((ens.hard & we).any(axis=(0, 2)).mean())
        for k in (DANGER, CAUTION, ADVISORY):
            if p_level[k] >= config.UNLIKELY_P:
                ens_level = k
                break

    level = max(det_max, ens_level)
    if level == NONE:
        return None

    p = p_level[level] if p_level else None
    det_hit = det_max >= level
    likelihood = likelihood_of(p, det_hit)

    det_hard_any = bool((det.hard & w).any())
    hard = level == DANGER and (det_hard_any or (p_hard or 0.0) >= config.UNLIKELY_P)
    hard_likelihood = likelihood_of(p_hard, det_hard_any) if hard else None

    # Where and when: deterministic cells at this level, else ensemble cells.
    if det_hit:
        cells = det_lvl >= level
    else:
        assert ens is not None
        frac = (np.where(w[:, None, :], ens.level, NONE) >= level).mean(axis=1)  # (C, H)
        cells = frac >= config.UNLIKELY_P
    chunk_ids = [int(c) for c in np.flatnonzero(cells.any(axis=1))]
    hours = np.flatnonzero(cells.any(axis=0))
    t_from = int(pf.times[hours[0]]) if hours.size else None
    t_to = int(pf.times[hours[-1]]) if hours.size else None

    value = _extreme(spec, det.value, cells)
    low = high = None
    if ens is not None and spec.code in RANGE_HAZARDS:
        we = w[:, None, :]
        vals = np.where(we, ens.value, np.nan)  # (C, M, H)
        by_member = np.moveaxis(vals, 1, 0).reshape(vals.shape[1], -1)  # (M, C*H)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN members are dropped below
            per_member = (np.nanmax if spec.worst == "max" else np.nanmin)(by_member, axis=1)
        per_member = per_member[~np.isnan(per_member)]
        if per_member.size:
            low, high = (float(x) for x in np.percentile(per_member, [10, 90]))

    f = Finding(
        spec.code,
        spec.label,
        level,
        likelihood,
        p,
        hard,
        hard_likelihood,
        "",
        spec.source,
        chunk_ids,
        t_from,
        t_to,
        value,
        low,
        high,
        spec.unit,
    )
    f.message = describe(f, pf.chunks)
    return f


def _extreme(spec: HazardSpec, values: np.ndarray, cells: np.ndarray) -> float | None:
    sel = values[cells]
    sel = sel[~np.isnan(sel)]
    if not sel.size:
        return None
    return float(sel.max() if spec.worst == "max" else sel.min())


# --- wording ------------------------------------------------------------------------------------
def hhmm(ts: int) -> str:
    return dt.datetime.fromtimestamp(ts, FINLAND_TZ).strftime("%H:%M")


def where_text(chunk_ids: list[int], chunks: list[ChunkInfo]) -> str:
    if not chunk_ids:
        return "on the route"
    names = [chunks[i].name for i in chunk_ids if chunks[i].name]
    a, b = chunks[chunk_ids[0]].dist_from_km, chunks[chunk_ids[-1]].dist_to_km
    span = f"km {a:.1f}-{b:.1f}"
    if names:
        return f"near {', '.join(dict.fromkeys(names))}, {span}"
    return span


def describe(f: Finding, chunks: list[ChunkInfo]) -> str:
    where = where_text(f.chunks, chunks)
    when = ""
    if f.time_from is not None and f.time_to is not None:
        when = (
            f", {hhmm(f.time_from)}-{hhmm(f.time_to)}"
            if f.time_to != f.time_from
            else (f", around {hhmm(f.time_from)}")
        )
    chance = ""
    if f.likelihood and f.probability is not None:
        chance = f" ({f.likelihood}, {f.probability * 100:.0f}% of forecast versions)"
    elif f.likelihood:
        chance = f" ({f.likelihood})"

    rng = ""
    if f.value_low is not None and f.value_high is not None:
        rng = f"; forecast versions range {f.value_low:.0f} to {f.value_high:.0f} {f.unit}"
    v = f.value
    match f.code:
        case "wind":
            core = f"Gusts up to {v:.0f} m/s" if v is not None else "Strong gusts"
        case "cold":
            core = f"Wind chill down to {v:.0f} C" if v is not None else "Severe cold"
        case "thunderstorm":
            core = (
                "Thunderstorms"
                if f.level == DANGER
                else "Unstable air that can build showers or storms"
            )
        case "wet_cold":
            core = "Rain with wind at 0-10 C, which chills fast (hypothermia risk)"
        case "ice":
            core = {
                DANGER: "Freezing rain: glaze ice on rock and trail",
                CAUTION: "Icy trail likely: wet ground refreezing",
                ADVISORY: "Deep snow on the ground",
            }[f.level]
        case "visibility":
            core = f"Visibility down to {v:.0f} m" if v is not None else "Poor visibility"
            rng = ""
        case "heat":
            core = f"Feels like up to {v:.0f} C" if v is not None else "Heat"
        case _:
            core = f.label
    return f"{core} {where}{when}{chance}{rng}."

"""Preparation checklist generated from what actually fired, each item with its reason."""

from __future__ import annotations

from dataclasses import dataclass

from hikesafe.engine.assess.assessment import Assessment
from hikesafe.engine.hazards.rules import ADVISORY, CAUTION


@dataclass
class ChecklistItem:
    item: str
    reason: str


def build_checklist(
    a: Assessment,
    duration_h: float,
    min_temp: float | None,
    max_feels: float | None,
    snow_depth_m: float | None,
    group_note: str | None = None,
) -> list[ChecklistItem]:
    by = {f.code: f for f in a.findings}
    out: list[ChecklistItem] = []

    def add(item: str, reason: str) -> None:
        out.append(ChecklistItem(item, reason))

    if "wet_cold" in by or ("cold" in by and _rain_expected(a)):
        add(
            "Waterproof jacket and trousers, plus a spare warm layer in a dry bag",
            "Rain with wind near 0-10 C chills fast.",
        )
    if "cold" in by and by["cold"].level >= CAUTION:
        add(
            "Insulated jacket, hat, mittens and a face cover",
            f"Wind chill down to {by['cold'].value:.0f} C on the route (frostbite risk on exposed skin).",
        )
    elif min_temp is not None and min_temp < 0:
        add("Warm hat, gloves and an insulating layer", f"Temperatures down to {min_temp:.0f} C.")
    if "wind" in by and by["wind"].level >= ADVISORY:
        add(
            "Windproof shell; plan a sheltered turnaround point",
            "Strong gusts on exposed sections.",
        )
    if "ice" in by and by["ice"].level >= CAUTION:
        add("Microspikes or crampons, and walking poles", "Icy trail conditions expected.")
    if snow_depth_m is not None and snow_depth_m >= 0.3:
        add("Snowshoes or skis, and gaiters", f"Snow depth around {snow_depth_m * 100:.0f} cm.")
    elif snow_depth_m is not None and snow_depth_m >= 0.05:
        add(
            "Waterproof boots and gaiters",
            f"Snow on the ground (about {snow_depth_m * 100:.0f} cm).",
        )
    if "visibility" in by:
        add(
            "Map, compass and offline GPS track; know the route markings",
            "Low visibility makes navigation on open fells hard.",
        )
    dark = a.darkness
    if dark.level >= ADVISORY or (dark.margin_s is not None and dark.margin_s < 3600):
        add("Headlamp with spare batteries", "Little or no daylight margin at the end of the hike.")
    if "heat" in by or (max_feels is not None and max_feels >= 25):
        add("Extra water (0.5-1 l per hour), sun hat and sunscreen", "Warm conditions.")
    if "thunderstorm" in by:
        add("A plan to get off exposed ground quickly", "Thunderstorm risk on the route.")

    water_l = max(1.0, round(duration_h * 0.4, 1))
    add(
        f"About {water_l:.1f} l of water and food for {duration_h:.0f} h",
        "Sized to the planned duration (roughly 0.4 l per hour in cool weather).",
    )
    add("Charged phone, a power bank and the 112 Suomi app", "Emergency calls share your location.")
    if duration_h >= 5 or a.verdict != "good":
        add(
            "Tell someone your route and expected return time",
            "Standard practice for longer or riskier hikes.",
        )
    if group_note:
        add("Extra layers and snacks for the whole group", f"Group note: {group_note}.")
    return out


def _rain_expected(a: Assessment) -> bool:
    return any(f.code in ("wet_cold", "thunderstorm") for f in a.findings)

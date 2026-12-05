"""Forecast correction interface.

The engine calls `correct()` on every forecast it uses (deterministic and each ensemble version)
before the hazard rules see it. Until the ML model is trained, `IdentityCorrector` passes the raw
forecast through unchanged, and the result says so.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class SiteContext:
    """Terrain description of a forecast location: what the ML model learns from."""

    lat: float
    lon: float
    ele: float
    exposed: bool
    terrain: dict[str, float] | None = None  # see correction.features.terrain_from_rings


@dataclass
class CorrectionInfo:
    active: bool
    name: str
    version: str | None = None
    note: str = ""
    low_confidence_sites: int = 0


class Corrector(Protocol):
    info: CorrectionInfo

    def correct(
        self,
        weather: dict[str, np.ndarray],
        times: np.ndarray,
        sites: list[SiteContext],
        lead_hours: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Return corrected copies. Arrays are (sites, ..., hours); unknown variables pass through."""
        ...


class IdentityCorrector:
    def __init__(self) -> None:
        self.info = CorrectionInfo(
            active=False, name="none", note="Raw forecast: no correction applied."
        )

    def correct(self, weather, times, sites, lead_hours):
        return weather

"""ML forecast correction (LightGBM), trained by ml/train.py.

Corrects temperature, mean wind and gusts by adding the predicted forecast error. Works for the
deterministic forecast (sites, hours) and each ensemble version (sites, members, hours).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from hikesafe.engine.correction.base import CorrectionInfo, SiteContext
from hikesafe.engine.correction.features import FORECAST_VARS, build_matrix

TARGET_VARS = {"t": "temperature_2m", "ws": "wind_speed_10m", "wg": "wind_gusts_10m"}


class MLCorrector:
    def __init__(self, bundle: dict) -> None:
        self.bundle = bundle
        self.models = bundle["models"]
        self.range = bundle["terrain_range"]
        self.info = CorrectionInfo(
            active=True,
            name="LightGBM forecast correction",
            version=bundle["version"],
            note=(
                f"Temperature, wind and gusts corrected by a model trained on {bundle['stations']} FMI "
                "stations (MET Nordic forecasts vs measurements). See the evaluation report."
            ),
        )

    @classmethod
    def load(cls, path: Path) -> MLCorrector:
        return cls(joblib.load(path))

    def _low_confidence(self, site: SiteContext) -> bool:
        t = site.terrain or {}
        for k in ("ele", "rel_1km", "rel_3km"):
            lo, hi = self.range[k]
            span = hi - lo
            if k in t and not (lo - 0.1 * span <= t[k] <= hi + 0.1 * span):
                return True
        return False

    def correct(self, weather, times, sites, lead_hours):
        if any(s.terrain is None for s in sites):
            return weather  # terrain unavailable: leave the raw forecast (pipeline reports it)
        out = {k: v.copy() for k, v in weather.items()}
        ref = weather.get("wind_gusts_10m", weather.get("temperature_2m"))
        if ref is None:
            return weather
        shape = ref.shape  # (C, H) or (C, M, H)
        low = 0
        for i, site in enumerate(sites):
            low += self._low_confidence(site)
            idx_iter = [()] if len(shape) == 2 else [(m,) for m in range(shape[1])]
            rows, slots = [], []
            for extra in idx_iter:
                fc = {v: weather[v][(i, *extra)] for v in FORECAST_VARS if v in weather}
                rows.append(build_matrix(fc, times, site.terrain))
                slots.append(extra)
            X = np.vstack(rows)
            for key, var in TARGET_VARS.items():
                if var not in weather:
                    continue
                delta = self.models[key][0.5].predict(X)
                delta = np.where(
                    np.isfinite(X[:, 0 if key == "t" else (4 if key == "ws" else 5)]), delta, 0.0
                )
                for j, extra in enumerate(slots):
                    seg = delta[j * times.size : (j + 1) * times.size]
                    out[var][(i, *extra)] = weather[var][(i, *extra)] + seg
        if "wind_speed_10m" in out:
            out["wind_speed_10m"] = np.maximum(out["wind_speed_10m"], 0.0)
        if "wind_gusts_10m" in out and "wind_speed_10m" in out:
            out["wind_gusts_10m"] = np.maximum(out["wind_gusts_10m"], out["wind_speed_10m"])
        self.info.low_confidence_sites = low
        return out

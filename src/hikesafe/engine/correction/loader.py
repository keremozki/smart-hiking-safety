"""Pick the forecast corrector: the trained ML model when one is installed, else identity."""

from __future__ import annotations

from pathlib import Path

from hikesafe.engine.correction.base import Corrector, IdentityCorrector


def load_corrector(models_dir: Path) -> Corrector:
    bundle = models_dir / "correction" / "model.joblib"
    if bundle.exists():
        try:
            from hikesafe.engine.correction.ml import MLCorrector  # needs the `ml` extras
        except ImportError:
            return IdentityCorrector()
        return MLCorrector.load(bundle)
    return IdentityCorrector()

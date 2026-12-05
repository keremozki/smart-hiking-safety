import numpy as np
import pytest

from hikesafe.engine.correction.base import SiteContext
from hikesafe.engine.correction.features import (
    FEATURE_NAMES,
    RING_BEARINGS,
    build_matrix,
    ring_points,
    terrain_from_rings,
)
from hikesafe.engine.correction.ml import MLCorrector
from hikesafe.engine.geo import haversine_m


def test_ring_points_are_at_the_right_distance():
    pts = ring_points(68.0, 24.0)
    assert len(pts) == 2 * RING_BEARINGS
    assert haversine_m(68.0, 24.0, *pts[0]) == pytest.approx(1000, rel=0.01)
    assert haversine_m(68.0, 24.0, *pts[RING_BEARINGS]) == pytest.approx(3000, rel=0.01)


def test_terrain_features_for_a_summit():
    t = terrain_from_rings(
        68.0, 800.0, [700.0] * RING_BEARINGS + [500.0] * (RING_BEARINGS - 1) + [450.0]
    )
    assert t["rel_1km"] == pytest.approx(100)
    assert t["rel_3km"] > 300
    assert t["rugged_3km"] == pytest.approx(50)
    assert t["above_treeline"] == 1.0


def test_build_matrix_shape_and_missing_vars():
    times = 1_796_421_600 + 3600 * np.arange(5)
    terrain = terrain_from_rings(68.0, 300.0, [300.0] * (2 * RING_BEARINGS))
    X = build_matrix(
        {"wind_speed_10m": np.full(5, 4.0), "wind_gusts_10m": np.full(5, 8.0)}, times, terrain
    )
    assert X.shape == (5, len(FEATURE_NAMES))
    col = FEATURE_NAMES.index
    assert np.all(X[:, col("fc_gust_factor")] == 2.0)
    assert np.all(np.isnan(X[:, col("fc_t")]))  # absent variable -> NaN, never a made-up value


class Shift:
    """Stand-in for a trained model: predicts a constant forecast error."""

    def __init__(self, delta: float) -> None:
        self.delta = delta

    def predict(self, X):
        return np.full(len(X), self.delta)


def bundle():
    return {
        "version": "test",
        "stations": 3,
        "models": {"wg": {0.5: Shift(3.0)}, "ws": {0.5: Shift(-10.0)}, "t": {0.5: Shift(-1.0)}},
        "terrain_range": {
            k: [0.0, 1000.0] for k in ("ele", "rel_1km", "rel_3km", "rugged_3km", "lat")
        },
    }


def sites(n):
    terr = terrain_from_rings(68.0, 600.0, [500.0] * (2 * RING_BEARINGS))
    return [SiteContext(68.0, 24.0, 600.0, True, dict(terr)) for _ in range(n)]


def test_corrector_on_deterministic_and_ensemble_shapes():
    c = MLCorrector(bundle())
    times = 1_796_421_600 + 3600 * np.arange(4)
    det = {
        "temperature_2m": np.zeros((2, 4)),
        "wind_speed_10m": np.full((2, 4), 5.0),
        "wind_gusts_10m": np.full((2, 4), 9.0),
    }
    out = c.correct(det, times, sites(2), np.zeros(4))
    assert np.all(out["wind_gusts_10m"] == 12.0)
    assert np.all(out["temperature_2m"] == -1.0)
    assert np.all(out["wind_speed_10m"] == 0.0)  # clamped, never negative
    assert np.all(det["wind_gusts_10m"] == 9.0)  # input untouched

    ens = {k: np.repeat(v[:, None, :], 51, axis=1) for k, v in det.items()}
    out_e = c.correct(ens, times, sites(2), np.zeros(4))
    assert out_e["wind_gusts_10m"].shape == (2, 51, 4) and np.all(out_e["wind_gusts_10m"] == 12.0)


def test_corrector_flags_terrain_outside_training_range():
    c = MLCorrector(bundle())
    odd = sites(1)
    odd[0].terrain["ele"] = 5000.0
    times = 1_796_421_600 + 3600 * np.arange(2)
    c.correct({"wind_gusts_10m": np.full((1, 2), 9.0)}, times, odd, np.zeros(2))
    assert c.info.low_confidence_sites == 1


def test_corrector_skips_without_terrain():
    c = MLCorrector(bundle())
    s = sites(1)
    s[0].terrain = None
    w = {"wind_gusts_10m": np.full((1, 2), 9.0)}
    assert c.correct(w, np.arange(2), s, np.zeros(2)) is w

"""Tunable constants for the engine.

Every value marked PROVISIONAL is a starting point that still needs a cited source or a test
against real data before we rely on it. Keep the source notes next to the numbers so the
presentation and final report can point at exactly one place.
"""

# --- Route handling ---------------------------------------------------------------------------
RESAMPLE_STEP_M = 100.0  # distance between resampled route points

# Weather sample chunks: a new sample point starts when the route has moved this far from the
# chunk's first point, or climbed/descended this much. The chunk is represented by its HIGHEST
# point (conservative: colder and windier than the chunk average).
SAMPLE_MAX_DIST_M = 1500.0
SAMPLE_MAX_ELE_DIFF_M = 75.0
SAMPLE_MAX_COUNT = 40  # fine samples (deterministic forecast)
ENSEMBLE_MAX_COUNT = 12  # coarse samples (ensemble is ~25 km resolution anyway)


# Exposure: PROVISIONAL tree-line estimate for Finnish Lapland. Fell tops above the mountain
# birch line are treated as exposed. Pallas/Ylläs tree line is roughly 450-550 m; Kilpisjärvi
# roughly 600 m. South of ~66 deg N there is no open fell terrain, so nothing is exposed by height.
def treeline_m(lat: float) -> float:
    if lat >= 68.5:
        return 550.0
    if lat >= 66.0:
        return 480.0
    return 10_000.0


# --- Pace (Tobler) ------------------------------------------------------------------------------
# Tobler (1993): v = 6 * exp(-3.5 * |s + 0.05|) km/h, s = rise/run. On-trail walking.
PACE_FACTORS = {"slower": 0.8, "average": 1.0, "faster": 1.2}  # PROVISIONAL
DEFAULT_BREAK_MIN_PER_HOUR = 10.0
# Arrival-time range: PROVISIONAL. People run late more often than early, so it is asymmetric.
ETA_EARLY_FRACTION = 0.10
ETA_LATE_FRACTION = 0.15
# Snow slows walking. PROVISIONAL factors; formula times are flagged as less reliable on snow.
SNOW_SPEED_FACTORS = [(0.30, 0.6), (0.10, 0.8)]  # (min snow depth m, speed factor), deepest first

# --- Ensemble probability wording ----------------------------------------------------------------
LIKELY_P = 0.50
POSSIBLE_P = 0.20
UNLIKELY_P = 0.05

# --- Optimizer ------------------------------------------------------------------------------------
OPTIMIZER_STEP_MIN = 30
OPTIMIZER_DEFAULT_DAYS = 5
OPTIMIZER_TOP_N = 3

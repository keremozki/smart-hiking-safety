# Smart Hiking Safety System

A hiking-planning aid for Finland that checks the weather **where you will be, at the time you will
be there**, and says **how sure the forecast is**.

Give it a route (a Finnish trail preset, a GPX file, or a line drawn on the map) and a start time.
It works out your timetable along the route, fetches height-adjusted forecasts for each stretch,
corrects them with a machine-learning model, runs hazard rules on the main forecast and on all 51
ensemble versions, and returns a verdict, the reasons, better start times and a preparation checklist.

> Planning aid, not a safety guarantee. Forecasts can be wrong and change. Always check FMI warnings
> and local conditions.

## Data → model → action

| Data | Model | Action |
| --- | --- | --- |
| Route (OSM presets, GPX, drawn) + Copernicus elevation | Resampling, exposure, timetable (Tobler + pace + arrival range) | "Turnaround between 11:01 and 11:52" |
| Open-Meteo MET Nordic forecast + ECMWF 51-version ensemble | ML forecast correction (LightGBM, trained on FMI stations) | Corrected weather per stretch and hour |
| Sun position (astral) | Hazard rules (wind, cold, thunderstorm, wet-cold, ice, visibility, heat, darkness) + ensemble probabilities | Verdict with top 3 reasons ("likely, 67% of forecast versions") |
| | Best-time finder (every 30 min over 5 days) | "Wed 09:30 is better: darkness danger → none" |
| | Checklist rules | What to bring, each item with its reason |

Full plan: [docs/PLAN.md](docs/PLAN.md). ML evaluation: [docs/ml/evaluation.md](docs/ml/evaluation.md).

## Run it

Requirements: [uv](https://docs.astral.sh/uv/) and Node 20+.

```bash
uv sync --group ml           # Python 3.12 + dependencies (ml group loads the correction model)
cd web && npm install && npm run build && cd ..
uv run --group ml uvicorn hikesafe.api.app:app --port 8000
# open http://127.0.0.1:8000
```

Development with hot reload: run the API as above with `--reload`, then `cd web && npm run dev`
and open http://localhost:5173 (API calls are proxied to port 8000).

### Demo mode (replay)

"Saved data (demo mode)" in the form replays a recorded forecast, so a presentation gives the same
result whatever the weather is that day. You can still change the start time and pace on the same
date. Record a new snapshot with "Save this plan's forecast for replay"; recordings are stored in
`data/replay/`.

## Live site and deployment

Live: **https://smart-hiking-safety.web.app** (Firebase Hosting + a Python Cloud Function in
europe-north1, Hamina). The public site is read-only: it serves the demo snapshot and live
forecasts but does not record new snapshots.

```bash
firebase deploy --project smart-hiking-safety
```

Deploy builds the web app and copies the engine, model and demo snapshot into `functions/`
(`scripts/build_functions.py`). The function needs `functions/venv` with
`functions/requirements.txt` installed (Python 3.12), e.g.
`uv venv functions/venv --python 3.12 && uv pip install -r functions/requirements.txt --python functions/venv`.

## Tests

```bash
uv run pytest
```

Covers each hazard rule at its thresholds, monotonicity (worse weather never lowers a level),
missing data never counting as safe, darkness incl. polar night and midnight sun, the verdict table,
the best-time finder, record/replay, the ML corrector, and the API on a recorded snapshot.

## Machine learning: forecast correction

```bash
uv sync --group ml
uv run --group ml python ml/fetch_fmi.py         # FMI hourly observations, all stations
uv run --group ml python ml/select_stations.py   # choose stations + terrain features
uv run --group ml python ml/fetch_forecasts.py   # archived MET Nordic forecasts at those stations
uv run --group ml python ml/build_dataset.py
uv run --group ml python ml/train.py             # evaluation report + data/models/correction/model.joblib
```

The model learns the forecast's error from terrain and weather features (never station identity),
and is evaluated on stations it never saw during a year it never saw. The app picks the model up
automatically when `data/models/correction/model.joblib` exists; the "Forecast correction" switch
in the results compares raw and corrected forecasts.

## Project layout

```
src/hikesafe/engine/   pure Python logic: route, pace, weather, correction, hazards, assess, optimizer, checklist
src/hikesafe/api/      FastAPI layer + presets
src/hikesafe/data/     preset routes (built by scripts/build_presets.py from OpenStreetMap)
ml/                    offline training pipeline
web/                   React + TypeScript + MapLibre interface
tests/                 pytest suite (+ a recorded replay fixture)
docs/                  plan and ML evaluation report
```

## Data sources and licences

- Weather: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0), MET Norway Nordic and ECMWF models
- Observations for training: [Finnish Meteorological Institute open data](https://en.ilmatieteenlaitos.fi/open-data) (CC BY 4.0)
- Elevation: Copernicus GLO-90 via Open-Meteo
- Trails and map data: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (ODbL); map tiles © [OpenTopoMap](https://opentopomap.org) (CC-BY-SA)
- Daylight: calculated locally with [astral](https://github.com/sffjunkie/astral)

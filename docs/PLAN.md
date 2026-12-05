# Smart Hiking Safety System: Full Plan (v1)

> Status: draft for Kerem and Eymen to review. Written 2026-12-05, based on Eymen's product brief and the decisions made in the planning chat.
> Anything marked **(provisional)** is a starting value that must be sourced or tested before we rely on it. Anything marked **(verify)** is a fact we still need to check against current documentation.

---

## 1. What we are building

A web app that tells a hiker, for a specific route and start time in Finland:

1. **Where they will be, and when.** It estimates their timetable along the route, as a range rather than one exact time.
2. **What the weather will be at each of those points, at those times.** It uses the elevation of each point, and the forecast is corrected by our machine learning model.
3. **How sure the forecast is.** It uses many forecast versions run with slightly different starting data (an "ensemble"), so it can say things like "about 70% chance of dangerous gusts".
4. **What that means.** A clear verdict, the hazards behind it in plain language, a better start time if there is one, and a preparation checklist.

**One-sentence pitch:** the app checks the weather where you will actually be, at the time you will be there, and tells you how sure it is.

### Decisions already made

| Topic | Decision |
|---|---|
| Region | Finland first (Lapland fells are the main hazard terrain) |
| Core model | Rules for each hazard, based on published guidance, plus forecast probabilities from the ensemble. **No 0–100 score.** |
| Machine learning part | **Forecast correction:** learn the forecast's mistakes from past Open-Meteo forecasts compared with FMI station readings |
| Walking pace | Standard hiking-speed formula (Tobler) + slower/average/faster setting + arrival-time range. No machine learning (we have no real hike data). |
| Fake data | Used only for tests and clearly labelled demo profiles. Never used to prove the model is accurate. |
| App type | Proper web app: Python engine + API, React interface with a real map |
| Language restriction | None from the course |

---

## 2. The data → model → action chain

```text
DATA                               MODEL                                 ACTION
-----                              -----                                 ------
Route (GPX / drawn / preset)  -->  Route resampling + elevation     -->  Timetable with ranges
Elevation (DEM)               -->  Pace model (Tobler + setting)    -->  "Ridge between 12:00 and 12:40"
Open-Meteo forecast + ensemble-->  ML forecast correction           -->  Corrected weather per point/hour
FMI observations (training)   -->  (trained offline)
Daylight / sun position       -->  Hazard rules (wind, cold, storm, -->  Verdict + hazard explanations
FMI warnings                       ice, wet-cold, visibility, dark)
                                   Probability from ensemble        -->  "70% chance of gusts above X"
                                   Best-time finder                 -->  "Saturday 09:00 is better because..."
                                   Checklist rules                  -->  Preparation checklist
```

Every warning the user sees can be traced back to a rule, an input value, a data source, and a time.

---

## 3. Data sources (checked 2026-12-05)

| Source | What we use it for | Facts checked | Licence |
|---|---|---|---|
| **Open-Meteo Forecast API** | Hourly temperature, apparent (feels-like) temperature, wind, gusts, precipitation, snowfall, snow depth, visibility, CAPE (thunderstorm energy), weather codes, freezing level height; daily sunrise, sunset, daylight duration | `elevation` parameter for height-adjusted forecasts (default 90 m terrain map); `timezone=auto`; many coordinates in one call; up to 16 days. MET Norway Nordic model: 1 km, 2.5 days. ECMWF: up to 15 days. | CC BY 4.0, free for non-commercial use under 10,000 calls/day |
| **Open-Meteo Ensemble API** | Probabilities (ECMWF IFS, 51 versions, 15 days; ICON-EU-EPS, 40 versions, 5 days) | Includes `wind_gusts_10m`, `cape`, `visibility`, `snowfall`, `freezing_level_height` | Same. **(verify)** The pricing page contradicts itself on whether ensemble and historical data are free for non-commercial use. |
| **Open-Meteo Historical Forecast API** | ML training: what was forecast in the past | MET Nordic archive from 2022-11-15, ECMWF IFS HRES 9 km from 2017, hourly | Same |
| **Open-Meteo Previous Runs API** **(verify)** | ML training by forecast lead time (how far ahead the forecast was made) | Needed if we correct 2–5 day forecasts differently from same-day forecasts | Same |
| **Open-Meteo Elevation API** | Route elevations | Copernicus GLO-90 (90 m), 100 points per request | Attribution to Copernicus + Open-Meteo |
| **Open-Meteo Geocoding API** | Place search | GeoNames-based; `countryCode=FI` filter | Attribution to GeoNames |
| **FMI open data (WFS)** | ML training: what actually happened at weather stations; weather warnings | `opendata.fmi.fi/wfs`, stored query `fmi::observations::weather::multipointcoverage`; warnings available in CAP format; limit 20,000 requests/day; Python library `fmiopendata` | CC BY 4.0 |
| **OpenStreetMap (Overpass API)** | Preset routes (marked hiking routes such as Karhunkierros, Pallas–Hetta), land cover for "is this point exposed?" | **(verify)** route relations exist and are complete | ODbL (attribution) |
| **LIPAS** (University of Jyväskylä) | Optional: hiking areas, huts and shelters | Open API v2, CC BY 4.0; no dedicated hiking-trail type confirmed yet | CC BY 4.0 |
| **`astral` Python library** | Civil twilight (very relevant in Finland), polar night detection | Calculated locally, no API | Apache 2.0 |

**Notes that change the design:**
- `lightning_potential` is **not** available for Finland (it only covers Central Europe). Thunderstorm risk will come from **CAPE + thunderstorm weather codes (95/96/99) + precipitation**.
- Open-Meteo returns times in UTC unless `timezone=auto` is set. Daylight-saving changes are ignored within one response, so we will request `timeformat=unixtime` and convert to local time ourselves.
- We cache every API response (see §8) to stay well within rate limits and to make demos reproducible.

---

## 4. Product features

### 4.1 Plan a hike (input)
- **Route:** one of three ways:
  1. Upload a GPX file.
  2. Draw it on the map (click points; v1 is a straight line between them, with snapping to trails as a possible later upgrade).
  3. Pick a preset Finnish route (about 5–8 curated routes from OSM, e.g. Karhunkierros, Pallas–Hetta, Saana, Kiilopää loops).
- **Start date and time.**
- **Pace:** slower / average / faster.
- **Break time:** default 10 min per hour (editable).
- **Optional:** "Plan an out-and-back" toggle, and a group note for the checklist (e.g. children).
- **No accounts and no personal data.** Age, gender and nationality are never asked for.

### 4.2 Timetable along the route
- The route is resampled to points about every 100 m, each with elevation from the terrain map.
- Speed on each piece comes from Tobler's hiking formula: speed = 6 · e^(−3.5 · |slope + 0.05|) km/h, multiplied by the pace setting (slower 0.8 / average 1.0 / faster 1.2) **(provisional)**.
- A snow adjustment slows the pace when snow depth is significant **(provisional)**, with a warning that formula-based times are less reliable on snow.
- Breaks are added as time.
- **Arrival range:** the uncertainty grows along the route (e.g. ±10% of elapsed moving time) **(provisional)**. Every hazard check covers the whole range, not just the most likely time.

### 4.3 Corrected weather along the route
- Route points are grouped into "weather sample points" (roughly one per forecast grid cell, plus extra points at high places such as summits and passes). One API call fetches all of them, each with its own `elevation`.
- For each route point we take the forecast hours that cover its arrival range.
- The raw forecast goes through the **ML correction** (§6), then into the hazard rules.
- **"Raw vs corrected" switch:** the user, or the instructor during the demo, can see exactly what the ML changed.

### 4.4 Hazard rules
Each rule takes the weather at one point and hour, and the point's exposure, and returns a level: **none / advisory / caution / danger**, the reason, and the source of its threshold. Some rules are **hard stops**: if they fire with enough probability, the verdict cannot be "go", whatever else is true.

| Hazard | Inputs | Starting logic (all thresholds **provisional**, to be sourced) | Hard stop? |
|---|---|---|---|
| **Thunderstorm** | Weather code 95/96/99, CAPE, precipitation | Code 95+ → danger; CAPE > 1000 J/kg with showers → caution; worse on exposed points | Yes, on exposed points |
| **Wind / gusts** | Corrected gusts, exposure | Exposed: caution ≥ 15 m/s, danger ≥ 20 m/s; sheltered/forest: higher limits. Align with FMI fell wind warning levels **(verify)** | Danger level on exposed points |
| **Cold / wind chill** | Temperature, wind (standard wind chill formula used by FMI and Environment Canada) | Frostbite risk bands from the Environment Canada wind chill table (e.g. ≤ −28 → caution, ≤ −40 → danger) | Danger level |
| **Wet-cold (hypothermia)** | Temperature 0–10 °C, rain, wind | Rain ≥ 1 mm/h and wind ≥ 8 m/s in that temperature band → caution. This is the classic dangerous combination, often worse than dry cold. | No |
| **Ice / snow underfoot** | Freezing rain codes 66/67, temperature crossing 0 °C after precipitation, snow depth | Freezing rain → danger; refreeze after rain → caution; snow depth > X → advisory (equipment) | Freezing rain on exposed points |
| **Visibility / navigation** | Visibility, fog codes 45/48, exposure | < 1 km on open fell → caution; < 200 m → danger | No (but strong) |
| **Darkness** | Arrival range compared with sunset, civil twilight, polar night | Latest arrival after civil dusk → danger; within 30 min → caution; polar night → special message | Yes (unless the user says they plan a night hike) |
| **Heat** (summer) | Apparent temperature, duration | Feels-like ≥ 27 °C for long stretches → advisory/caution | No |
| **Official warnings** | FMI CAP warnings for the area and time | Shown separately as "Official FMI warning", never mixed into our own levels | Shown, not computed |
| **Missing data** | Any variable missing or stale | Level = **unknown**, shown explicitly. **Never treated as safe.** | Shown as a limitation |

**Exposure:** a point counts as exposed if it is above the local tree line, or on open land cover (OSM `natural=heath/bare_rock/fell`), or noticeably higher than its surroundings (from the terrain map). v1 uses elevation and land cover only and labels this a simplification.

### 4.5 Probabilities (ensemble)
- For each route point and hour, each rule runs on **every ensemble version** (corrected).
- The share of versions that hit "danger" becomes a probability: "danger in 34 of 51 forecast versions, about 67%".
- Probability levels **(provisional)**: ≥ 50% = likely, 20–50% = possible, 5–20% = unlikely but worth knowing.
- Short range (≤ 2.5 days): the high-detail MET Nordic forecast gives the main values and the ensemble gives the probabilities. Longer range: ECMWF plus its ensemble.

### 4.6 Verdict
A fixed decision table, not a score:

| Verdict | When |
|---|---|
| **Don't go** | Any hard stop is *likely* anywhere in the arrival range |
| **Reconsider** | A hard stop is *possible*, or any danger is likely |
| **Go with care** | Caution-level hazards, or danger that is only *unlikely* |
| **Good conditions** | Only advisories or nothing; still says "conditions can change" |

Every verdict comes with its top 3 reasons, each pointing to a place on the route and a time ("Wind: gusts 19–23 m/s on Taivaskero, 12:00–13:00, likely").

### 4.7 Best-time finder
1. Try start times every 30 min across the next N days (default 5; ensemble range up to 15).
2. For each start time, recompute the timetable and hazards (a cheap step, because the forecast is already downloaded).
3. Remove start times with any likely hard stop.
4. Rank the rest by: worst hazard level → total danger probability → daylight margin → comfort (rain, cold).
5. Show the top 3 with the trade-off in words: "Saturday 09:00: 2 h less wind on the ridge, finish 1 h 30 before dusk."
6. If nothing qualifies, say so honestly: "No suitable start time in the next 5 days. Main reason: persistent strong winds on the fell section."

### 4.8 Preparation checklist
Generated by rules from the hazards that actually fired, not a generic list. For example: wet-cold → waterproof layers and a spare insulating layer; darkness margin < 1 h → headlamp; snow depth → spikes or snowshoes; long duration → water and food amounts based on duration and temperature. Each item says why it is there.

### 4.9 Trust and transparency (always visible)
- Data sources and when each was fetched.
- Which model forecast was used, and whether the ML correction is on.
- "This is a planning aid, not a safety guarantee. Check FMI warnings and local conditions."
- What the app does **not** know: avalanche terrain, river crossings, trail closures, personal fitness beyond the pace setting.

---

## 5. Interface

**Plan screen:** a large map (left or top) and a compact input panel: route, date/time, pace, and an "Analyse" button.

**Results screen:**
1. **Verdict banner:** the verdict, a one-line summary and the top 3 reasons. Uses text and icons, never colour alone.
2. **Route timeline:** distance along the bottom and time running through it, the elevation profile, coloured hazard bands, and arrival-range shading. Hovering a point shows the weather there at that time.
3. **Map:** the route coloured by worst hazard, with markers for key points (summit, pass, end).
4. **Hazard list:** each hazard with where, when, probability and the plain-language reason.
5. **Best start times:** the top 3 with trade-offs, and one click to switch.
6. **Checklist.**
7. **Sources, freshness and limits**, plus the "raw vs corrected" switch.

**Design rules (from the brief):** plain language, few cards, clear hierarchy, not dependent on colour, readable on a laptop presentation screen, and usable on a phone (hikers plan on phones). English first; Finnish UI as a later option.

**Map tiles:** the National Land Survey of Finland (MML) topographic map is the best for hikers (free API key) **(verify terms)**. The fallback is OpenFreeMap or OSM-based tiles.

---

## 6. Machine learning: forecast correction

### 6.1 The question it answers
"Given what the forecast says for this place and time, and what kind of place it is, what is the most likely real value, and how far off could it be?"

Targets, in priority order: **wind gusts**, **wind speed**, **temperature**. Gusts first because they drive the most hard stops on fells and are the variable forecasts most often get wrong in exposed terrain.

### 6.2 Training data
- **Observations (the truth):** FMI station data for about 40–80 stations across Finland. We deliberately include fell-top and Lapland stations (e.g. Kilpisjärvi Saana, Pallas area **(verify station names)**) plus forest and coastal stations for contrast. 10-minute data averaged to hourly.
- **Forecasts (what we correct):** Open-Meteo historical forecasts for the exact station coordinates and elevations, from the same models the app uses (MET Nordic for short range, ECMWF for longer range), from late 2022 onwards. If the Previous Runs API is available, we also get forecasts made 1–5 days ahead, so the model learns how errors grow with lead time.
- **Size:** about 60 stations × about 3 years × 8,760 hours ≈ 1.5 million hourly pairs per variable. That is plenty.

### 6.3 Features (inputs to the model)
- The raw forecast values: the target variable, plus related ones (wind, gust, temperature, humidity, cloud cover, precipitation, pressure tendency if available).
- **Lead time** (hours ahead the forecast was made).
- Time: hour of day and day of year, encoded as cycles.
- **Terrain, not station identity:** station elevation, the elevation difference between the station and the model's grid, how much higher the point is than its surroundings at several radii, land cover / tree-line status, distance to the coast.
- Snow depth (snow changes temperature behaviour).

The model never sees the station's name or ID. It only learns from *kinds of places*, so it can be applied to any point on a route.

### 6.4 Models (we compare all three; simplest first)
1. **Baseline 0:** the raw forecast, with no correction.
2. **Baseline 1:** simple linear bias correction (the classic "MOS" approach used by weather services).
3. **Main model:** gradient-boosted trees (LightGBM) predicting the forecast error, with **quantile outputs** (10th / 50th / 90th percentile) so the app gets a corrected value and an uncertainty range.

We only ship the main model if it beats both baselines on the held-out test.

### 6.5 Honest evaluation
- **Time split:** train on the earlier period and test on the most recent full year. This stops the model from learning about weather events it will later be tested on.
- **Station split:** whole stations are held out (grouped cross-validation), so the score reflects places the model has never seen. That is what happens on a real route.
- **Metrics:** average error (MAE), bias, and, most important for safety, **threshold skill**. When the observed gust was above the danger limit, how often did raw vs corrected forecasts catch it, and how many false alarms were there?
- **Reported separately for exposed fell stations** compared with others.
- Output: an evaluation report with charts (error before/after, threshold hit rate, examples of specific storm days) for the presentation and final submission.

### 6.6 How it plugs into the app
- Training runs offline (`ml/` pipeline) and exports a model file with its version and evaluation summary.
- The engine loads the model and corrects every forecast value it uses, including each ensemble version **(provisional design choice: applying one correction to all ensemble versions is a common approximation; we document it)**.
- Places the model is unsure about (terrain unlike any training station) get a "lower confidence" flag rather than a silent correction.

---

## 7. Architecture

```text
web/ (React + TypeScript + Vite + MapLibre)
   |  HTTPS / JSON
   v
api/ (FastAPI)  -- thin layer: validation, request/response models, caching
   |
   v
engine/ (pure Python package, fully unit-tested)
   ├── route/        GPX parsing, drawing input, resampling, elevation, exposure
   ├── pace/         Tobler formula, pace setting, snow adjustment, arrival ranges
   ├── weather/      Open-Meteo clients (forecast, ensemble, elevation, geocoding),
   │                 FMI warnings client, sample-point selection, caching, replay
   ├── correction/   loads ML model, applies correction + confidence flag
   ├── hazards/      one module per hazard rule, each with documented thresholds
   ├── assess/       probabilities, verdict table, explanations
   ├── optimizer/    best-time finder
   └── checklist/    preparation rules
ml/ (offline training pipeline)
   ├── fetch/        FMI observations, Open-Meteo historical forecasts, station terrain features
   ├── features/     feature building
   ├── train/        baselines + LightGBM
   └── evaluate/     metrics, report generation
```

**Why this split:** the engine has no web code in it, so every rule, the timetable and the ML correction can be tested directly with saved data. The API stays thin. The frontend only displays what the engine returns. The ML pipeline is separate because it runs rarely and needs very different dependencies.

**Caching and replay:**
- Every external response is stored (SQLite or files), keyed by request and fetch time.
- **Replay mode:** load a saved snapshot ("Pallas–Hetta, 14 Jan 2027 storm") so demos and tests give the same result every time. Replay data is labelled on screen as saved data with its original fetch time.

**Tooling:** Python 3.12, `uv` for dependencies, `pytest`, `ruff`; Node with `pnpm`, `vitest`, Playwright for end-to-end tests; GitHub Actions to run tests on every push. Git repository from day one.

**Hosting:** runs locally first. If we want a public link, a small free or cheap host for the API (e.g. Fly.io or Render) plus static hosting for the frontend. Not needed to start.

---

## 8. Testing

| Layer | How |
|---|---|
| Hazard rules | Unit tests for each rule at, below and above each threshold. **Monotonicity tests:** more wind never lowers the wind level; colder never lowers the cold level. |
| Missing data | Tests confirming that missing values produce "unknown", never "none". |
| Timetable | Known routes with hand-calculated Tobler times; arrival range widens along the route; time zone and daylight-saving handling. |
| Darkness | Fixed dates including polar night (Utsjoki, December) and midnight sun (June). |
| Scenarios | Saved real API responses for the brief's scenarios: mild dry day, strong wind on an exposed fell, heavy rain, deep cold, finishing after dusk, missing data, two start times with different trade-offs. Each has an expected verdict. |
| Best-time finder | Synthetic forecasts where the correct answer is obvious (one clean window); "no suitable window" case. |
| ML | Pipeline tests on small data; planted-pattern check (fake data with a known bias, confirm the model finds it, labelled as a code check only); real evaluation report as in §6.5. |
| API | Request/response tests with replay data. |
| Frontend | Component tests; Playwright end-to-end on replay mode (plan → results → switch to best time). |

---

## 9. Build order

Each phase ends with something that works and is tested. No dates; we go as fast as the work allows.

| Phase | Deliverable | Notes |
|---|---|---|
| **0. Setup** | Repo, tooling, CI, README, licence and attribution file | |
| **1. Data layer** | Open-Meteo clients (forecast, ensemble, elevation, geocoding), caching, replay snapshots | First real data flowing |
| **2. Route + timetable** | GPX upload, resampling, elevations, Tobler + pace setting, arrival ranges | |
| **3. Hazard engine v1** | All rules except official warnings, verdict table, explanations, scenario tests | Single-forecast version first |
| **4. First end-to-end** | FastAPI + web UI: map, route input, results (verdict, timeline, hazard list) | The whole data → model → action chain visible |
| **5. Probabilities** | Ensemble integration, probability wording, verdict uses likely/possible | |
| **6. Best-time finder + checklist** | | |
| **7. ML forecast correction** | Data pipeline, baselines, LightGBM, evaluation report, integration, raw/corrected switch | Can run in parallel with phases 4–6: it only needs the data layer |
| **8. Finland polish** | FMI warnings, preset routes from OSM, exposure from land cover, MML map tiles, polar night messaging | |
| **9. Final quality** | Accessibility pass, phone layout, docs, presentation material, final report figures | |

**Parallel work:** phase 7 (ML) is independent of the frontend work, so it can run alongside phases 4–6, either as a background agent task or split between Kerem and Eymen if you want to divide the work.

---

## 10. Presentation story (what the demo shows)

1. **Problem:** a normal forecast for "Hetta" says 6 m/s. That number is for the village, not the fell top at 13:00.
2. **Input:** load the Pallas–Hetta preset, choose tomorrow at 08:00, average pace.
3. **Data → model:** the timetable appears ("Taivaskero 12:00–12:40"), the weather is sampled along the route, the raw forecast is corrected, and the ensemble gives probabilities.
4. **Action:** "Reconsider. Gusts 19–23 m/s on Taivaskero, likely (67%). Finish 25 min before dusk."
5. **Change an input, the output changes:** switch to the suggested start time. The verdict improves and the explanation says why.
6. **The ML, proven:** flip raw ↔ corrected and show the evaluation chart (gust error before/after at stations the model never saw, and danger-gust hit rate).
7. **Honesty:** sources, limits, and "planning aid, not a guarantee".

All of this runs on a replay snapshot, so the demo works the same whatever the weather is on the day.

---

## 11. Open questions and risks

| # | Item | Plan |
|---|---|---|
| 1 | Are Open-Meteo ensemble and historical APIs free for our non-commercial student use? (Their pricing page contradicts itself.) | Check the terms or ask Open-Meteo. Fallback: FMI's own forecast data for training. |
| 2 | Previous Runs API availability (lead-time-aware training) | Check docs in phase 7; without it, correct same-day forecasts and state the limitation. |
| 3 | Threshold sources for each hazard | Each rule file cites its source (FMI, Environment Canada, mountain safety guidance); thresholds stay labelled provisional until sourced. |
| 4 | Station coverage on exposed fells may be thin | Report fell-station results separately; mark low-confidence corrections. |
| 5 | Exposure estimation is approximate | Label it as a simplification in the UI and the report. |
| 6 | Pace uncertainty is assumed, not measured | Conservative range, stated openly; personal pace learning listed as future work. |
| 7 | Course deliverables (report? code? video?) for the final submission | Kerem/Eymen to confirm from course materials. |
| 8 | Name | "TrailGuard" is a placeholder; check for conflicts before using it publicly. |
| 9 | MML map tile terms and API key | Check in phase 8; OSM-based tiles as the fallback. |

---

## 12. Out of scope (for now)
Accounts, saved plans, notifications, avalanche assessment, river crossings, trail snapping/routing, personal pace learning from the user's own hikes, countries other than Finland, native mobile app. All are possible later and none is needed for the core product.

import { useCallback, useEffect, useState } from 'react'
import { api } from './api'
import { MapView } from './components/MapView'
import { PlanForm, type PlanState } from './components/PlanForm'
import { Results } from './components/Results'
import { finnishNow } from './format'
import type { AnalyseRequest, AnalysisResult, BestOption, Preset, Snapshot } from './types'

const tomorrow = finnishNow(24)

export default function App() {
  const [presets, setPresets] = useState<Preset[]>([])
  const [snapshots, setSnapshots] = useState<Snapshot[]>([])
  const [plan, setPlan] = useState<PlanState>({
    mode: 'preset',
    presetId: 'pallas-taivaskero',
    gpxText: null,
    gpxName: null,
    date: tomorrow.date,
    time: '10:00',
    pace: 'average',
    breaks: 10,
    nightHike: false,
    snapshotId: '',
  })
  const [drawPoints, setDrawPoints] = useState<[number, number][]>([])
  const [correctionOn, setCorrectionOn] = useState(true)
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [hoverKm, setHoverKm] = useState<number | null>(null)
  const [readOnly, setReadOnly] = useState(false)

  useEffect(() => {
    api.presets().then((r) => setPresets(r.routes)).catch((e) => setError(String(e.message ?? e)))
    api.snapshots().then((r) => setSnapshots(r.snapshots)).catch(() => {})
    api.health().then((h) => setReadOnly(h.read_only)).catch(() => {})
  }, [])

  const set = (patch: Partial<PlanState>) => {
    setPlan((p) => {
      const next = { ...p, ...patch }
      // Choosing saved data loads the recorded plan into the form.
      if (patch.snapshotId) {
        const snap = snapshots.find((s) => s.id === patch.snapshotId)
        if (snap) {
          const r = snap.request
          next.mode = r.route.preset_id ? 'preset' : r.route.points ? 'draw' : 'gpx'
          if (r.route.preset_id) next.presetId = r.route.preset_id
          next.date = r.start.slice(0, 10)
          next.time = r.start.slice(11, 16)
          next.pace = r.pace
          next.breaks = r.break_min_per_hour
          if (r.route.points) setDrawPoints(r.route.points)
        }
      }
      return next
    })
  }

  const buildRequest = useCallback(
    (over: Partial<PlanState> = {}, correction = correctionOn): AnalyseRequest => {
      const s = { ...plan, ...over }
      const route =
        s.mode === 'preset' ? { preset_id: s.presetId } : s.mode === 'gpx' ? { gpx: s.gpxText ?? '', name: s.gpxName ?? undefined } : { points: drawPoints }
      return {
        route,
        start: `${s.date}T${s.time}:00`,
        pace: s.pace,
        break_min_per_hour: s.breaks,
        night_hike: s.nightHike,
        search_days: 5,
        use_correction: correction,
        snapshot_id: s.snapshotId || null,
      }
    },
    [plan, drawPoints, correctionOn],
  )

  const run = async (req: AnalyseRequest) => {
    setBusy(true)
    setError(null)
    try {
      setResult(await api.analyse(req))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const pickTime = (o: BestOption) => {
    const patch = { date: o.start.slice(0, 10), time: o.start.slice(11, 16) }
    setPlan((p) => ({ ...p, ...patch }))
    run(buildRequest(patch))
  }

  const toggleCorrection = (on: boolean) => {
    setCorrectionOn(on)
    run(buildRequest({}, on))
  }

  const record = async () => {
    const title = window.prompt('Name for this saved forecast', `${presets.find((p) => p.id === plan.presetId)?.name ?? 'Route'} ${plan.date}`)
    if (!title) return
    setBusy(true)
    setError(null)
    try {
      const r = await api.record(title, buildRequest({ snapshotId: '' }))
      setResult(r)
      const list = await api.snapshots()
      setSnapshots(list.snapshots)
      setPlan((p) => ({ ...p, snapshotId: r.replay?.id ?? '' }))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const preview = plan.mode === 'preset' ? presets.find((p) => p.id === plan.presetId) ?? null : null

  return (
    <div className="app">
      <aside className="panel">
        <header className="brand">
          <h1>Smart Hiking Safety</h1>
          <p>Checks the weather where you will be, at the time you will be there, and how sure the forecast is.</p>
        </header>
        <PlanForm
          state={plan}
          set={(patch) => {
            set(patch)
            if (patch.mode || patch.presetId) setResult(null)
          }}
          presets={presets}
          snapshots={snapshots}
          drawCount={drawPoints.length}
          onUndoDraw={() => setDrawPoints((d) => d.slice(0, -1))}
          onClearDraw={() => setDrawPoints([])}
          onSubmit={() => run(buildRequest())}
          onRecord={record}
          readOnly={readOnly}
          busy={busy}
        />
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        {result && (
          <Results
            result={result}
            busy={busy}
            onPickTime={pickTime}
            onToggleCorrection={toggleCorrection}
            correctionOn={correctionOn}
            onHoverKm={setHoverKm}
          />
        )}
        <footer className="foot">
          Weather: Open-Meteo (CC BY 4.0). Elevation: Copernicus GLO-90. Trails: OpenStreetMap contributors (ODbL).
          Planning aid only.
        </footer>
      </aside>
      <main className="map-wrap">
        <MapView
          result={result}
          preview={preview}
          drawMode={plan.mode === 'draw'}
          drawPoints={drawPoints}
          onDrawClick={(lat, lon) => {
            if (plan.mode === 'draw') {
              setDrawPoints((d) => [...d, [lat, lon]])
              setResult(null)
            }
          }}
          highlightKm={hoverKm}
        />
      </main>
    </div>
  )
}

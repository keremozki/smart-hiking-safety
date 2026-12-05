import type { Pace, Preset, Snapshot } from '../types'

export type RouteMode = 'preset' | 'gpx' | 'draw'

export interface PlanState {
  mode: RouteMode
  presetId: string
  gpxText: string | null
  gpxName: string | null
  date: string
  time: string
  pace: Pace
  breaks: number
  nightHike: boolean
  snapshotId: string
}

interface Props {
  state: PlanState
  set: (patch: Partial<PlanState>) => void
  presets: Preset[]
  snapshots: Snapshot[]
  drawCount: number
  onUndoDraw: () => void
  onClearDraw: () => void
  onSubmit: () => void
  onRecord: () => void
  readOnly: boolean
  busy: boolean
}

export function PlanForm(p: Props) {
  const { state: s, set } = p
  const preset = p.presets.find((x) => x.id === s.presetId)
  const replay = p.snapshots.find((x) => x.id === s.snapshotId)
  const canSubmit =
    !p.busy && (s.mode === 'preset' ? !!s.presetId : s.mode === 'gpx' ? !!s.gpxText : p.drawCount >= 2)

  return (
    <form
      className="plan"
      onSubmit={(e) => {
        e.preventDefault()
        if (canSubmit) p.onSubmit()
      }}
    >
      <fieldset className="segmented" aria-label="Route source">
        {(['preset', 'gpx', 'draw'] as const).map((m) => (
          <label key={m} className={s.mode === m ? 'on' : ''}>
            <input type="radio" name="mode" checked={s.mode === m} onChange={() => set({ mode: m })} />
            {m === 'preset' ? 'Finnish trails' : m === 'gpx' ? 'Upload GPX' : 'Draw on map'}
          </label>
        ))}
      </fieldset>

      {s.mode === 'preset' && (
        <div className="field">
          <label htmlFor="preset">Trail</label>
          <select id="preset" value={s.presetId} onChange={(e) => set({ presetId: e.target.value })}>
            {p.presets.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name} ({r.length_km} km)
              </option>
            ))}
          </select>
          {preset && <p className="hint">{preset.area}. {preset.description}</p>}
        </div>
      )}

      {s.mode === 'gpx' && (
        <div className="field">
          <label htmlFor="gpx">GPX file</label>
          <input
            id="gpx"
            type="file"
            accept=".gpx,application/gpx+xml"
            onChange={async (e) => {
              const f = e.target.files?.[0]
              if (f) set({ gpxText: await f.text(), gpxName: f.name })
            }}
          />
          {s.gpxName && <p className="hint">Loaded {s.gpxName}</p>}
        </div>
      )}

      {s.mode === 'draw' && (
        <div className="field">
          <p className="hint">Click on the map to add points along your route ({p.drawCount} so far).</p>
          <div className="row">
            <button type="button" className="ghost" onClick={p.onUndoDraw} disabled={!p.drawCount}>Undo point</button>
            <button type="button" className="ghost" onClick={p.onClearDraw} disabled={!p.drawCount}>Clear</button>
          </div>
        </div>
      )}

      <div className="row">
        <div className="field">
          <label htmlFor="date">Date</label>
          <input id="date" type="date" value={s.date} onChange={(e) => set({ date: e.target.value })} required />
        </div>
        <div className="field">
          <label htmlFor="time">Start</label>
          <input id="time" type="time" step={900} value={s.time} onChange={(e) => set({ time: e.target.value })} required />
        </div>
      </div>

      <div className="row">
        <fieldset className="field">
          <legend>Your pace</legend>
          <div className="segmented small">
            {(['slower', 'average', 'faster'] as const).map((pc) => (
              <label key={pc} className={s.pace === pc ? 'on' : ''}>
                <input type="radio" name="pace" checked={s.pace === pc} onChange={() => set({ pace: pc })} />
                {pc[0].toUpperCase() + pc.slice(1)}
              </label>
            ))}
          </div>
        </fieldset>
        <div className="field narrow">
          <label htmlFor="breaks">Breaks (min/h)</label>
          <input id="breaks" type="number" min={0} max={60} value={s.breaks} onChange={(e) => set({ breaks: Number(e.target.value) })} />
        </div>
      </div>

      <label className="check">
        <input type="checkbox" checked={s.nightHike} onChange={(e) => set({ nightHike: e.target.checked })} />
        I plan to hike in the dark with lights
      </label>

      <details className="demo" open={!!s.snapshotId}>
        <summary>Saved data (demo mode)</summary>
        <p className="hint">
          Replays a recorded forecast so results are the same every time. You can still change the start time and pace on
          the same day.
        </p>
        <select value={s.snapshotId} onChange={(e) => set({ snapshotId: e.target.value })} aria-label="Saved data">
          <option value="">Live forecast</option>
          {p.snapshots.map((x) => (
            <option key={x.id} value={x.id}>
              {x.title}
            </option>
          ))}
        </select>
        {replay && <p className="hint">Recorded {new Date(replay.now).toLocaleString('en-GB', { timeZone: 'Europe/Helsinki' })}.</p>}
        {!s.snapshotId && !p.readOnly && (
          <button type="button" className="ghost" onClick={p.onRecord} disabled={!canSubmit}>
            Save this plan's forecast for replay
          </button>
        )}
      </details>

      <button type="submit" className="primary" disabled={!canSubmit}>
        {p.busy ? 'Checking the route...' : 'Check this hike'}
      </button>
    </form>
  )
}

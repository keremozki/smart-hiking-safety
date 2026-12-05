import { LEVEL_COLOR, LEVEL_LABEL, VERDICT_STYLE, dayLabel, hhmm } from '../format'
import type { AnalysisResult, BestOption, Finding } from '../types'
import { Timeline } from './Timeline'

interface Props {
  result: AnalysisResult
  busy: boolean
  onPickTime: (opt: BestOption) => void
  onToggleCorrection: (on: boolean) => void
  correctionOn: boolean
  onHoverKm: (km: number | null) => void
}

export function Results({ result, busy, onPickTime, onToggleCorrection, correctionOn, onHoverKm }: Props) {
  const { assessment: a, timetable: t, route } = result
  const v = VERDICT_STYLE[a.verdict]
  return (
    <div className={`results ${busy ? 'is-busy' : ''}`}>
      <section className="verdict" style={{ borderColor: v.color }} aria-label="Verdict">
        <div className="verdict-head">
          <span className="verdict-icon" style={{ background: v.color }} aria-hidden>
            {v.icon}
          </span>
          <div>
            <h2 style={{ color: v.color }}>{a.verdict_label}</h2>
            <p className="verdict-sub">
              {route.name}, {dayLabel(t.start)} {hhmm(t.start)}. Back between {t.end_label}.
            </p>
          </div>
        </div>
        {a.reasons.length > 0 ? (
          <ol className="reasons">
            {a.reasons.map((f) => (
              <li key={f.code}>
                <LevelTag f={f} /> {f.message}
              </li>
            ))}
          </ol>
        ) : (
          <p>No hazards found for this plan. Conditions can still change: check again before you leave.</p>
        )}
        {a.unknowns.length > 0 && (
          <p className="unknowns">
            <strong>Not checked:</strong> {a.unknowns.join(' ')}
          </p>
        )}
      </section>

      {result.official_warnings.length > 0 && (
        <section className="official" aria-label="Official FMI warnings">
          <h3>Official FMI warnings for this area and time</h3>
          <ul>
            {result.official_warnings.map((w) => (
              <li key={w.headline + w.onset}>
                <strong>{w.headline}</strong>
                <span>
                  {w.event}, {dayLabel(w.onset)} {hhmm(w.onset)} to {dayLabel(w.expires)} {hhmm(w.expires)}. {w.description}
                </span>
              </li>
            ))}
          </ul>
          <p className="muted small">Issued by the Finnish Meteorological Institute. Shown as published; not part of this app's own assessment.</p>
        </section>
      )}

      <section aria-label="Route profile">
        <div className="section-head">
          <h3>Where you will be, and when</h3>
          <p className="muted">
            {route.length_km} km, {route.ascent_m} m of climbing, {route.exposed_km} km above the tree line.
            Walking {t.moving_h.toFixed(1)} h plus {t.break_h.toFixed(1)} h of breaks
            {t.snow_factor < 1 ? `, slowed for snow (${Math.round((t.snow_depth_m ?? 0) * 100)} cm)` : ''}.
          </p>
        </div>
        <Timeline result={result} onHover={onHoverKm} />
        <div className="legend" aria-label="Legend">
          {(['none', 'advisory', 'caution', 'danger'] as const).map((l) => (
            <span key={l}>
              <i style={{ background: LEVEL_COLOR[l] }} /> {LEVEL_LABEL[l]}
            </span>
          ))}
        </div>
      </section>

      <section aria-label="Better start times">
        <h3>Better start times</h3>
        {result.best_times.options.length ? (
          <ul className="options">
            {result.best_times.options.map((o) => (
              <li key={o.start}>
                <button className="option" onClick={() => onPickTime(o)} disabled={busy}>
                  <span className="option-time">{o.label}</span>
                  <span className="option-verdict" style={{ color: VERDICT_STYLE[o.verdict].color }}>
                    {o.verdict_label}
                  </span>
                  <span className="option-why">{o.tradeoff}</span>
                </button>
              </li>
            ))}
          </ul>
        ) : (
          <p>{result.best_times.message}</p>
        )}
        <p className="muted small">Checked {result.best_times.searched} start times, every 30 minutes.</p>
      </section>

      {a.findings.length > 3 && (
        <section aria-label="All hazards">
          <h3>All hazards found</h3>
          <ul className="findings">
            {a.findings.map((f) => (
              <li key={f.code}>
                <LevelTag f={f} /> {f.message}
                <span className="source">Basis: {f.source}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section aria-label="Daylight">
        <h3>Daylight</h3>
        <p>
          {a.daylight.civil_dawn && (
            <>
              First light {hhmm(a.daylight.civil_dawn)}
              {a.daylight.sunrise ? `, sunrise ${hhmm(a.daylight.sunrise)}` : ', the sun does not rise'}
              {a.daylight.sunset ? `, sunset ${hhmm(a.daylight.sunset)}` : ''}, dark at {hhmm(a.daylight.civil_dusk)}.{' '}
            </>
          )}
          {a.daylight.message}
        </p>
      </section>

      <section aria-label="Checklist">
        <h3>What to bring</h3>
        <ul className="checklist">
          {result.checklist.map((c) => (
            <li key={c.item}>
              <strong>{c.item}</strong>
              <span>{c.reason}</span>
            </li>
          ))}
        </ul>
      </section>

      <section aria-label="Sources and limits" className="sources">
        <h3>Sources and limits</h3>
        <label className="switch">
          <input type="checkbox" checked={correctionOn} onChange={(e) => onToggleCorrection(e.target.checked)} disabled={busy} />
          <span>
            Forecast correction (machine learning): {result.correction.active ? `on, ${result.correction.name}` : 'off'}
          </span>
        </label>
        <p className="muted small">
          {result.correction.note}
          {result.correction.low_confidence_sites > 0 &&
            ` ${result.correction.low_confidence_sites} point(s) on this route have terrain unlike any training station, so the correction there is less certain.`}
        </p>
        {result.official_warnings_note && <p className="muted small">{result.official_warnings_note}</p>}
        <ul>
          {result.sources.map((s) => (
            <li key={s.name}>
              <strong>{s.name}</strong>: {s.detail} ({s.licence}){s.fetched_at ? `, fetched ${hhmm(s.fetched_at)}` : ''}
            </li>
          ))}
        </ul>
        {result.replay && (
          <p className="replay-note">
            Saved data: "{result.replay.title}", recorded {new Date(result.replay.recorded_at).toLocaleString('en-GB', { timeZone: 'Europe/Helsinki' })}.
            This is not a live forecast.
          </p>
        )}
        <p className="disclaimer">{result.disclaimer} The app does not know about avalanche terrain, river crossings or trail closures.</p>
      </section>
    </div>
  )
}

function LevelTag({ f }: { f: Finding }) {
  return (
    <span className="level-tag" style={{ borderColor: LEVEL_COLOR[f.level] }}>
      {f.hard_stop ? 'Hard stop: ' : ''}
      {f.label}, {LEVEL_LABEL[f.level].toLowerCase()}
    </span>
  )
}

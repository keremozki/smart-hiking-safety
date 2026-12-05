import { useMemo, useState } from 'react'
import { LEVEL_COLOR, LEVEL_LABEL, WEATHER_CODES, fmt, hhmm } from '../format'
import type { AnalysisResult, Chunk } from '../types'

const W = 600
const L = 74
const R = 16
const PROFILE_TOP = 44
const PROFILE_BOTTOM = 150
const BAND_Y = 160
const EXPOSED_Y = 182
const AXIS_Y = 202

interface Props {
  result: AnalysisResult
  onHover: (km: number | null) => void
}

export function Timeline({ result, onHover }: Props) {
  const [hover, setHover] = useState<Chunk | null>(null)
  const { route, chunks, assessment } = result
  const total = route.length_km
  const x = (km: number) => L + (km / total) * (W - L - R)

  const { path, area, eMin, eMax } = useMemo(() => {
    const step = Math.max(1, Math.floor(route.points.length / 300))
    const pts = route.points.filter((_, i) => i % step === 0 || i === route.points.length - 1)
    const eles = pts.map((p) => p[2])
    const lo = Math.floor((Math.min(...eles) - 20) / 50) * 50
    const hi = Math.ceil((Math.max(...eles) + 20) / 50) * 50
    const y = (e: number) => PROFILE_BOTTOM - ((e - lo) / (hi - lo)) * (PROFILE_BOTTOM - PROFILE_TOP)
    const d = pts.map((p, i) => `${i ? 'L' : 'M'}${x(p[3] / 1000).toFixed(1)} ${y(p[2]).toFixed(1)}`).join(' ')
    return { path: d, area: `${d} L${x(total)} ${PROFILE_BOTTOM} L${x(0)} ${PROFILE_BOTTOM} Z`, eMin: lo, eMax: hi }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [route])

  const ticks = useMemo(() => {
    const stepKm = total > 30 ? 5 : total > 12 ? 2 : 1
    const out: { km: number; eta: string }[] = []
    for (let km = 0; km <= total + 1e-6; km += stepKm) {
      const c = chunks.find((ch) => km >= ch.km_from && km <= ch.km_to) ?? chunks[chunks.length - 1]
      out.push({ km, eta: hhmm(c.eta_mid) })
    }
    return out
  }, [chunks, total])

  const dusk = assessment.daylight.civil_dusk
  const darkFrom = dusk ? chunks.find((c) => c.eta_late > dusk) : undefined
  // Named places along the way (not the start or finish).
  const named = route.labels
    .filter((l) => l.km > 0.2 && l.km < total - 0.2)
    .map((l) => ({ ...l, chunk: chunks.find((c) => l.km >= c.km_from && l.km <= c.km_to) ?? chunks[chunks.length - 1] }))

  return (
    <figure className="timeline">
      <figcaption className="sr-only">
        Elevation profile with conditions along the route and estimated arrival times.
      </figcaption>
      <svg viewBox={`0 0 ${W} 240`} role="img" aria-label="Route profile, conditions and times" onMouseLeave={() => { setHover(null); onHover(null) }}>
        <text x={L - 8} y={PROFILE_TOP + 4} textAnchor="end" className="axis">{eMax} m</text>
        <text x={L - 8} y={PROFILE_BOTTOM} textAnchor="end" className="axis">{eMin} m</text>
        <path d={area} fill="#e9e6df" />
        <path d={path} fill="none" stroke="#5b574f" strokeWidth={1.5} />

        {named.map((l) => {
          const anchor = l.km < total * 0.2 ? 'start' : l.km > total * 0.8 ? 'end' : 'middle'
          return (
            <g key={l.name}>
              <line x1={x(l.km)} x2={x(l.km)} y1={PROFILE_TOP - 6} y2={BAND_Y} stroke="#1d1d1b" strokeDasharray="2 3" />
              <text x={x(l.km)} y={PROFILE_TOP - 20} textAnchor={anchor} className="label strong">{l.name}</text>
              <text x={x(l.km)} y={PROFILE_TOP - 7} textAnchor={anchor} className="label">
                {hhmm(l.chunk.eta_early)}-{hhmm(l.chunk.eta_late)}
              </text>
            </g>
          )
        })}

        {darkFrom && (
          <g>
            <rect x={x(darkFrom.km_from)} y={PROFILE_TOP} width={x(total) - x(darkFrom.km_from)} height={BAND_Y - PROFILE_TOP} fill="#1d1d1b" opacity={0.08} />
            <text x={x(darkFrom.km_from) + 6} y={PROFILE_BOTTOM - 8} className="label">after civil dusk {hhmm(dusk)} (slow-end estimate)</text>
          </g>
        )}

        <text x={L - 8} y={BAND_Y + 12} textAnchor="end" className="axis">Conditions</text>
        {chunks.map((c) => (
          <rect key={`b${c.km_from}`} x={x(c.km_from)} y={BAND_Y} width={Math.max(1, x(c.km_to) - x(c.km_from))} height={16} fill={LEVEL_COLOR[c.level]} />
        ))}
        <text x={L - 8} y={EXPOSED_Y + 8} textAnchor="end" className="axis">Exposed</text>
        {chunks.filter((c) => c.exposed).map((c) => (
          <rect key={`e${c.km_from}`} x={x(c.km_from)} y={EXPOSED_Y} width={Math.max(1, x(c.km_to) - x(c.km_from))} height={8} fill="#5b574f" />
        ))}

        <line x1={L} x2={W - R} y1={AXIS_Y} y2={AXIS_Y} stroke="#b9b4aa" />
        {ticks.map((t) => (
          <g key={t.km}>
            <line x1={x(t.km)} x2={x(t.km)} y1={AXIS_Y} y2={AXIS_Y + 4} stroke="#b9b4aa" />
            <text x={x(t.km)} y={AXIS_Y + 17} textAnchor="middle" className="axis">{t.km} km</text>
            <text x={x(t.km)} y={AXIS_Y + 33} textAnchor="middle" className="axis muted">{t.eta}</text>
          </g>
        ))}

        {chunks.map((c) => (
          <rect
            key={`h${c.km_from}`}
            x={x(c.km_from)}
            y={PROFILE_TOP}
            width={Math.max(2, x(c.km_to) - x(c.km_from))}
            height={AXIS_Y - PROFILE_TOP}
            fill={hover === c ? 'rgba(29,29,27,0.06)' : 'transparent'}
            onMouseEnter={() => { setHover(c); onHover((c.km_from + c.km_to) / 2) }}
          />
        ))}
      </svg>
      <div className="timeline-detail" aria-live="polite">
        {hover ? <ChunkDetail c={hover} /> : <span className="muted">Point at the profile to see the forecast for that stretch at the time you will be there.</span>}
      </div>
    </figure>
  )
}

function ChunkDetail({ c }: { c: Chunk }) {
  const w = c.weather
  const code = w.weather_code === null ? null : WEATHER_CODES[w.weather_code] ?? `code ${w.weather_code}`
  return (
    <div className="chunk-detail">
      <strong>
        km {c.km_from.toFixed(1)}-{c.km_to.toFixed(1)}
        {c.name ? `, ${c.name}` : ''}
      </strong>
      <span>{hhmm(c.eta_early)}-{hhmm(c.eta_late)}</span>
      <span>{c.ele} m{c.exposed ? ', exposed' : ''}</span>
      <span>{fmt(w.temperature_2m, 0, ' °C')} (feels {fmt(w.apparent_temperature, 0, ' °C')})</span>
      <span>
        gusts {fmt(w.wind_gusts_10m, 0, ' m/s')}
        {c.weather_raw && c.weather_raw.wind_gusts_10m !== null && Math.abs((w.wind_gusts_10m ?? 0) - c.weather_raw.wind_gusts_10m) >= 0.5 && (
          <span className="muted"> (raw forecast {fmt(c.weather_raw.wind_gusts_10m, 0)})</span>
        )}
      </span>
      {code && <span>{code}</span>}
      <span className="level-tag" style={{ borderColor: LEVEL_COLOR[c.level] }}>{LEVEL_LABEL[c.level]}</span>
    </div>
  )
}

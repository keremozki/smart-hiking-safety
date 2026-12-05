import type { Level, Verdict } from './types'

export const LEVEL_COLOR: Record<Level, string> = {
  none: '#6f9a6a',
  advisory: '#d9a72b',
  caution: '#d9722a',
  danger: '#b8322a',
}

export const LEVEL_LABEL: Record<Level, string> = {
  none: 'No concern',
  advisory: 'Advisory',
  caution: 'Caution',
  danger: 'Danger',
}

export const VERDICT_STYLE: Record<Verdict, { color: string; icon: string }> = {
  good: { color: '#2f6f45', icon: '✓' },
  care: { color: '#a8681a', icon: '!' },
  reconsider: { color: '#b4501b', icon: '!!' },
  dont_go: { color: '#a3241c', icon: '✕' },
}

const levelOrder: Level[] = ['none', 'advisory', 'caution', 'danger']
export const levelFromRank = (r: number): Level => levelOrder[Math.max(0, Math.min(3, r))]

/** "2026-12-06T10:00+02:00" -> "10:00" (the API already sends Finnish local time). */
export const hhmm = (iso: string | null | undefined) => (iso ? iso.slice(11, 16) : '')

export const dayLabel = (iso: string) => {
  const d = new Date(iso)
  return d.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'Europe/Helsinki' })
}

export const fmt = (v: number | null | undefined, digits = 0, unit = '') =>
  v === null || v === undefined ? '-' : `${v.toFixed(digits)}${unit}`

/** Local Finnish date+time strings for <input type="date"/"time">. */
export function finnishNow(offsetHours = 0): { date: string; time: string } {
  const d = new Date(Date.now() + offsetHours * 3600_000)
  const parts = new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Europe/Helsinki',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  }).formatToParts(d)
  const get = (t: string) => parts.find((p) => p.type === t)?.value ?? ''
  return { date: `${get('year')}-${get('month')}-${get('day')}`, time: `${get('hour')}:${get('minute')}` }
}

export const WEATHER_CODES: Record<number, string> = {
  0: 'Clear', 1: 'Mostly clear', 2: 'Partly cloudy', 3: 'Overcast', 45: 'Fog', 48: 'Rime fog',
  51: 'Light drizzle', 53: 'Drizzle', 55: 'Heavy drizzle', 56: 'Freezing drizzle', 57: 'Freezing drizzle',
  61: 'Light rain', 63: 'Rain', 65: 'Heavy rain', 66: 'Freezing rain', 67: 'Freezing rain',
  71: 'Light snow', 73: 'Snow', 75: 'Heavy snow', 77: 'Snow grains', 80: 'Rain showers',
  81: 'Rain showers', 82: 'Violent showers', 85: 'Snow showers', 86: 'Heavy snow showers',
  95: 'Thunderstorm', 96: 'Thunderstorm, hail', 99: 'Thunderstorm, hail',
}

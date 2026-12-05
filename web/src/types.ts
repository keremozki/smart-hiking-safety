export type Level = 'none' | 'advisory' | 'caution' | 'danger'
export type Verdict = 'good' | 'care' | 'reconsider' | 'dont_go'
export type Pace = 'slower' | 'average' | 'faster'

export interface Preset {
  id: string
  name: string
  area: string
  description: string
  length_km: number
  preview: [number, number][]
}

export interface Finding {
  code: string
  label: string
  level: Level
  level_rank: number
  likelihood: 'likely' | 'possible' | 'unlikely' | null
  probability: number | null
  hard_stop: boolean
  message: string
  source: string
  value: number | null
  value_range: [number, number] | null
  unit: string
  time_from: string | null
  time_to: string | null
  km_from: number | null
  km_to: number | null
}

export interface Chunk {
  km_from: number
  km_to: number
  lat: number
  lon: number
  ele: number
  exposed: boolean
  name: string | null
  eta_early: string
  eta_mid: string
  eta_late: string
  level: Level
  level_rank: number
  weather: Record<string, number | null>
  weather_raw: Record<string, number | null> | null
}

export interface BestOption {
  start: string
  label: string
  verdict: Verdict
  verdict_label: string
  tradeoff: string
  top_reason: string | null
}

export interface AnalysisResult {
  route: {
    name: string
    source: string
    length_km: number
    ascent_m: number
    max_ele: number
    exposed_km: number
    labels: { name: string; lat: number; lon: number; km: number }[]
    points: [number, number, number, number][] // lat, lon, ele, dist_m
  }
  timetable: {
    start: string
    start_label: string
    end_early: string
    end_mid: string
    end_late: string
    end_label: string
    moving_h: number
    break_h: number
    pace: Pace
    snow_factor: number
    snow_depth_m: number | null
  }
  chunks: Chunk[]
  assessment: {
    verdict: Verdict
    verdict_label: string
    reasons: Finding[]
    findings: Finding[]
    unknowns: string[]
    daylight: {
      kind: string
      civil_dawn: string | null
      sunrise: string | null
      sunset: string | null
      civil_dusk: string | null
      message: string
      margin_min: number | null
    }
  }
  best_times: { options: BestOption[]; searched: number; message: string | null }
  checklist: { item: string; reason: string }[]
  correction: { active: boolean; name: string; version: string | null; note: string; low_confidence_sites: number }
  sources: { name: string; detail: string; licence: string; fetched_at: string | null }[]
  data_age_min: number
  generated_at: string
  disclaimer: string
  replay?: { id: string; title: string; recorded_at: string }
  official_warnings: { headline: string; event: string; severity: string; onset: string; expires: string; description: string }[]
  official_warnings_note: string | null
}

export interface Snapshot {
  id: string
  title: string
  now: string
  request: AnalyseRequest
}

export interface RouteInput {
  preset_id?: string
  gpx?: string
  points?: [number, number][]
  name?: string
}

export interface AnalyseRequest {
  route: RouteInput
  start: string
  pace: Pace
  break_min_per_hour: number
  night_hike: boolean
  search_days: number
  use_correction: boolean
  group_note?: string | null
  snapshot_id?: string | null
}

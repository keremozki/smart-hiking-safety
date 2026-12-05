import type { AnalyseRequest, AnalysisResult, Preset, Snapshot } from './types'

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  })
  const body = await res.json().catch(() => ({}))
  if (!res.ok) {
    const detail = body?.detail
    const msg = typeof detail === 'string' ? detail : Array.isArray(detail) ? detail.map((d) => d.msg).join('; ') : res.statusText
    throw new Error(msg || `Request failed (${res.status})`)
  }
  return body as T
}

export const api = {
  health: () => call<{ ok: boolean; correction: string; read_only: boolean }>('/api/health'),
  presets: () => call<{ routes: Preset[]; attribution: string }>('/api/presets'),
  snapshots: () => call<{ snapshots: Snapshot[] }>('/api/snapshots'),
  analyse: (req: AnalyseRequest) =>
    call<AnalysisResult>('/api/analyse', { method: 'POST', body: JSON.stringify(req) }),
  record: (title: string, request: AnalyseRequest) =>
    call<AnalysisResult>('/api/snapshots', { method: 'POST', body: JSON.stringify({ title, request }) }),
}

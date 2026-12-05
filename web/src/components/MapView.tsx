import * as maplibregl from 'maplibre-gl'
import type { GeoJSONSource, LngLatBoundsLike, MapMouseEvent } from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
// MapLibre v6 runs vector/GeoJSON work in a module worker; let Vite bundle it as its own chunk.
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url'
import { useEffect, useRef } from 'react'
import { LEVEL_COLOR } from '../format'
import type { AnalysisResult, Preset } from '../types'

interface Props {
  result: AnalysisResult | null
  preview: Preset | null
  drawMode: boolean
  drawPoints: [number, number][]
  onDrawClick: (lat: number, lon: number) => void
  highlightKm: number | null
}

maplibregl.setWorkerUrl(workerUrl)

const STYLE: maplibregl.StyleSpecification = {
  version: 8,
  sources: {
    topo: {
      type: 'raster',
      tiles: [
        'https://a.tile.opentopomap.org/{z}/{x}/{y}.png',
        'https://b.tile.opentopomap.org/{z}/{x}/{y}.png',
        'https://c.tile.opentopomap.org/{z}/{x}/{y}.png',
      ],
      tileSize: 256,
      maxzoom: 17,
      attribution:
        'Map: &copy; <a href="https://opentopomap.org">OpenTopoMap</a> (CC-BY-SA), data &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    },
  },
  layers: [{ id: 'topo', type: 'raster', source: 'topo' }],
}

const empty: GeoJSON.FeatureCollection = { type: 'FeatureCollection', features: [] }

function routeFeatures(r: AnalysisResult): GeoJSON.FeatureCollection {
  const pts = r.route.points
  const features: GeoJSON.Feature[] = r.chunks.map((c) => {
    const coords = pts
      .filter((p) => p[3] >= c.km_from * 1000 - 1 && p[3] <= c.km_to * 1000 + 101)
      .map((p) => [p[1], p[0]])
    return {
      type: 'Feature',
      properties: { color: LEVEL_COLOR[c.level], exposed: c.exposed },
      geometry: { type: 'LineString', coordinates: coords },
    }
  })
  return { type: 'FeatureCollection', features }
}

function markerFeatures(r: AnalysisResult): GeoJSON.FeatureCollection {
  const pts = r.route.points
  const first = pts[0]
  const last = pts[pts.length - 1]
  const near = (lat: number, lon: number, p: number[]) => Math.abs(lat - p[0]) < 0.002 && Math.abs(lon - p[1]) < 0.004
  const point = (label: string, lat: number, lon: number): GeoJSON.Feature => ({
    type: 'Feature',
    properties: { label },
    geometry: { type: 'Point', coordinates: [lon, lat] },
  })
  const loop = near(first[0], first[1], last)
  const features: GeoJSON.Feature[] = [point(loop ? 'Start and finish' : 'Start', first[0], first[1])]
  // Named places, except those sitting on the start or finish marker.
  r.route.labels
    .filter((l) => !near(l.lat, l.lon, first) && !near(l.lat, l.lon, last))
    .forEach((l) => features.push(point(l.name, l.lat, l.lon)))
  if (!loop) features.push(point('Finish', last[0], last[1]))
  return { type: 'FeatureCollection', features }
}

function bounds(coords: [number, number][]): LngLatBoundsLike | null {
  if (coords.length < 2) return null
  const lats = coords.map((c) => c[0])
  const lons = coords.map((c) => c[1])
  return [
    [Math.min(...lons), Math.min(...lats)],
    [Math.max(...lons), Math.max(...lats)],
  ]
}

export function MapView({ result, preview, drawMode, drawPoints, onDrawClick, highlightKm }: Props) {
  const ref = useRef<HTMLDivElement>(null)
  const map = useRef<maplibregl.Map | null>(null)
  const ready = useRef(false)
  const pending = useRef<(() => void)[]>([])
  const whenReady = (fn: () => void) => {
    if (ready.current) fn()
    else pending.current.push(fn)
  }
  const clickRef = useRef(onDrawClick)
  const drawRef = useRef(drawMode)
  clickRef.current = onDrawClick
  drawRef.current = drawMode

  useEffect(() => {
    if (!ref.current) return
    const m = new maplibregl.Map({ container: ref.current, style: STYLE, center: [25.5, 66.5], zoom: 4.6 })
    m.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right')
    m.addControl(new maplibregl.ScaleControl({ unit: 'metric' }), 'bottom-left')
    m.on('load', () => {
      m.addSource('preview', { type: 'geojson', data: empty })
      m.addSource('route', { type: 'geojson', data: empty })
      m.addSource('markers', { type: 'geojson', data: empty })
      m.addSource('draw', { type: 'geojson', data: empty })
      m.addSource('highlight', { type: 'geojson', data: empty })
      m.addLayer({ id: 'preview', type: 'line', source: 'preview', paint: { 'line-color': '#1f3a5f', 'line-width': 3, 'line-dasharray': [2, 1.5] } })
      m.addLayer({ id: 'route-casing', type: 'line', source: 'route', paint: { 'line-color': '#ffffff', 'line-width': 8 }, layout: { 'line-cap': 'round', 'line-join': 'round' } })
      m.addLayer({ id: 'route', type: 'line', source: 'route', paint: { 'line-color': ['get', 'color'], 'line-width': 5 }, layout: { 'line-cap': 'round', 'line-join': 'round' } })
      m.addLayer({ id: 'draw-line', type: 'line', source: 'draw', filter: ['==', '$type', 'LineString'], paint: { 'line-color': '#1f3a5f', 'line-width': 3 } })
      m.addLayer({ id: 'draw-pts', type: 'circle', source: 'draw', filter: ['==', '$type', 'Point'], paint: { 'circle-radius': 5, 'circle-color': '#fff', 'circle-stroke-color': '#1f3a5f', 'circle-stroke-width': 2 } })
      m.addLayer({ id: 'markers', type: 'circle', source: 'markers', paint: { 'circle-radius': 6, 'circle-color': '#1d1d1b', 'circle-stroke-color': '#fff', 'circle-stroke-width': 2 } })
      m.addLayer({ id: 'highlight', type: 'circle', source: 'highlight', paint: { 'circle-radius': 9, 'circle-color': 'rgba(0,0,0,0)', 'circle-stroke-color': '#1d1d1b', 'circle-stroke-width': 3 } })
      ready.current = true
      pending.current.forEach((fn) => fn())
      pending.current = []
    })
    m.on('click', (e: MapMouseEvent) => {
      if (drawRef.current) clickRef.current(e.lngLat.lat, e.lngLat.lng)
    })
    map.current = m
    return () => m.remove()
  }, [])

  // Popups with names for markers.
  useEffect(() => {
    const m = map.current
    if (!m) return
    const popups: maplibregl.Popup[] = []
    const apply = () => {
      popups.forEach((p) => p.remove())
      if (!result) return
      markerFeatures(result).features.forEach((f: GeoJSON.Feature) => {
        const [lon, lat] = (f.geometry as GeoJSON.Point).coordinates
        popups.push(
          new maplibregl.Popup({ closeButton: false, closeOnClick: false, className: 'map-label', offset: 10 })
            .setLngLat([lon, lat])
            .setText(String(f.properties?.label ?? ''))
            .addTo(m),
        )
      })
    }
    whenReady(apply)
    return () => popups.forEach((p) => p.remove())
  }, [result])

  useEffect(() => {
    const m = map.current
    if (!m) return
    const apply = () => {
      ;(m.getSource('route') as GeoJSONSource).setData(result ? routeFeatures(result) : empty)
      ;(m.getSource('markers') as GeoJSONSource).setData(result ? markerFeatures(result) : empty)
      const showPreview = !result && preview
      ;(m.getSource('preview') as GeoJSONSource).setData(
        showPreview
          ? { type: 'Feature', properties: {}, geometry: { type: 'LineString', coordinates: preview.preview.map((p) => [p[1], p[0]]) } }
          : empty,
      )
      const coords = result ? result.route.points.map((p) => [p[0], p[1]] as [number, number]) : preview?.preview ?? []
      const b = bounds(coords)
      if (b) m.fitBounds(b, { padding: 60, duration: 600, maxZoom: 13 })
    }
    whenReady(apply)
  }, [result, preview])

  useEffect(() => {
    const m = map.current
    if (!m) return
    const apply = () => {
      // Once a result is shown, its coloured line replaces the sketch.
      const pts = result ? [] : drawPoints
      const features: GeoJSON.Feature[] = pts.map((p) => ({ type: 'Feature', properties: {}, geometry: { type: 'Point', coordinates: [p[1], p[0]] } }))
      if (pts.length > 1)
        features.push({ type: 'Feature', properties: {}, geometry: { type: 'LineString', coordinates: pts.map((p) => [p[1], p[0]]) } })
      ;(m.getSource('draw') as GeoJSONSource).setData({ type: 'FeatureCollection', features })
      m.getCanvas().style.cursor = drawMode ? 'crosshair' : ''
    }
    whenReady(apply)
  }, [drawPoints, drawMode, result])

  useEffect(() => {
    const m = map.current
    if (!m || !ready.current) return
    let data: GeoJSON.FeatureCollection = empty
    if (result && highlightKm !== null) {
      const target = highlightKm * 1000
      const p = result.route.points.reduce((a, b) => (Math.abs(b[3] - target) < Math.abs(a[3] - target) ? b : a))
      data = { type: 'FeatureCollection', features: [{ type: 'Feature', properties: {}, geometry: { type: 'Point', coordinates: [p[1], p[0]] } }] }
    }
    ;(m.getSource('highlight') as GeoJSONSource).setData(data)
  }, [highlightKm, result])

  return <div ref={ref} className="map" role="region" aria-label="Route map" />
}

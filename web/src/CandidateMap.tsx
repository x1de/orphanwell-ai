import { type GeoJSONSource, Map as MapLibreMap } from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import { useEffect, useRef } from 'react'
import type { FeatureCollection } from 'geojson'

// Any GeoJSON FeatureCollection of points from /candidates.
type Collection = { type: 'FeatureCollection'; features: object[] }

// Free basemap, no API key. Swap for our own tiles when we go statewide.
const STYLE_URL = 'https://tiles.openfreemap.org/styles/positron'

export function CandidateMap({ data }: { data: Collection | undefined }) {
  const container = useRef<HTMLDivElement>(null)
  const map = useRef<MapLibreMap | null>(null)

  useEffect(() => {
    if (!container.current) return
    const m = new MapLibreMap({
      container: container.current,
      style: STYLE_URL,
      center: [-79.27, 41.84], // Warren County, PA
      zoom: 10,
    })
    m.on('load', () => {
      m.addSource('candidates', {
        type: 'geojson',
        data: { type: 'FeatureCollection', features: [] },
      })
      m.addLayer({
        id: 'candidates',
        type: 'circle',
        source: 'candidates',
        paint: {
          'circle-radius': 6,
          'circle-color': '#b45309',
          'circle-stroke-color': '#fff',
          'circle-stroke-width': 1,
        },
      })
    })
    map.current = m
    return () => m.remove()
  }, [])

  useEffect(() => {
    const m = map.current
    if (!m || !data) return
    const update = () =>
      (m.getSource('candidates') as GeoJSONSource | undefined)?.setData(data as FeatureCollection)
    if (m.isStyleLoaded()) update()
    else m.once('load', update)
  }, [data])

  return <div ref={container} className="map" />
}
